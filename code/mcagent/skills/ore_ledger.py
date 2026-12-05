"""全矿种台账记账、镐级门禁判定、顺手采矿与升级镐后回访 L2 原语（不注册到 REGISTRY）。

核心闭环：
1. 任何扫描发现的矿石无论当前镐级是否足够，均统一写入 `WorldResourceMemo`（按维度与矿类分类，随 checkpoint 持久化）；
2. 镐级足够时采下安全可达的矿并标记 `depleted`；可选短步沿已核验干路跟进暴露矿脉，并原路返回；
3. 若当前镐级不足（挖不动，如木镐见铁矿、石镐见钻石/金/红石/绿宝石矿、铁镐见远古残骸），绝不挖碎，保留在台账中；
4. 后续升级镐后，通过 `query_harvestable_memo_ores()` 查回台账中已满足镐级门禁的矿点导航复采，缺失/已被挖走则同步标记 `depleted`。
"""
from __future__ import annotations

import math
import time
from collections import ChainMap
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from heapq import heappop, heappush
from itertools import chain, pairwise, product
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..client import ApiError, _is_local_block_error
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .camp_plan import empty_slot_count, full_without_pickup_stack
from .declutter import DropUnconfirmed, drop_junk_in_place
from .items import AIR, NAV_FAIL_CODES, PICKAXE_ORDER, PLACEABLE_BLOCKS, STONE_OR_BETTER_PICKS, bare
from .mining import CARDINALS, MINE_FLUIDS, SOLID_SUPPORT, dry_footing, matches_fluid, under_feet
from .mining_terrain import (
    MINING_PROBE_MAX_AGE_S, has_mining_view, mining_block, mining_blocks, mining_name, section_mining_blocks,
)
from .sightline import (
    DIG_EYE_REACH, Point3, block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, feet_pos,
    foot_center, sight_envelope, voxel_line_cells,
)
from .stronghold import STRONGHOLD_SCAN_BLOCKS, record_stronghold
from .terrain_scan import OCCLUDED, terrain_blocks
from .voxel_cache import get_block_snapshot, track_local_mutation, voxel_cache_for
from .world_memo import CATEGORY_BLOCKS, is_lava_bucket_source, ledger_dimension, memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

Cell = tuple[int, int, int]
BeforeOreDig = Callable[[Cell], Generator[dict, None, bool | None]]

WOOD_OR_BETTER_PICKS: tuple[str, ...] = (
    "netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe",
    "copper_pickaxe", "stone_pickaxe", "golden_pickaxe", "wooden_pickaxe",
)
STONE_OR_BETTER_PICK_ORDER: tuple[str, ...] = tuple(
    pick for pick in PICKAXE_ORDER if pick in STONE_OR_BETTER_PICKS
)
IRON_OR_BETTER_PICK_ORDER: tuple[str, ...] = (
    "netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe",
)
DIAMOND_OR_BETTER_PICK_ORDER: tuple[str, ...] = (
    "netherite_pickaxe", "diamond_pickaxe",
)

ORE_CATEGORIES: tuple[str, ...] = (
    "diamond_ore", "ancient_debris", "emerald_ore", "gold_ore",
    "iron_ore", "lapis_ore", "redstone_ore", "coal_ore", "copper_ore", "quartz_ore",
)

#: 一次补足后够指南针/靶子/合成器/侦测器共用的红石库存；低于它才值得为支线再跑一趟。
REDSTONE_STOCK_TARGET = 8

OVERWORLD_ALL_ORES: tuple[str, ...] = (
    "diamond_ore", "deepslate_diamond_ore",
    "emerald_ore", "deepslate_emerald_ore",
    "gold_ore", "deepslate_gold_ore", "raw_gold_block",
    "iron_ore", "deepslate_iron_ore", "raw_iron_block",
    "lapis_ore", "deepslate_lapis_ore",
    "redstone_ore", "deepslate_redstone_ore",
    "coal_ore", "deepslate_coal_ore",
    "copper_ore", "deepslate_copper_ore", "raw_copper_block",
)
NETHER_ALL_ORES: tuple[str, ...] = (
    "ancient_debris", "nether_gold_ore", "nether_quartz_ore",
)

ORE_MIN_PICKS: dict[str, tuple[str, ...]] = {
    "coal_ore": WOOD_OR_BETTER_PICKS,
    "deepslate_coal_ore": WOOD_OR_BETTER_PICKS,
    "copper_ore": STONE_OR_BETTER_PICK_ORDER,
    "deepslate_copper_ore": STONE_OR_BETTER_PICK_ORDER,
    "raw_copper_block": STONE_OR_BETTER_PICK_ORDER,
    "nether_quartz_ore": WOOD_OR_BETTER_PICKS,
    "nether_gold_ore": WOOD_OR_BETTER_PICKS,
    "iron_ore": STONE_OR_BETTER_PICK_ORDER,
    "deepslate_iron_ore": STONE_OR_BETTER_PICK_ORDER,
    "raw_iron_block": STONE_OR_BETTER_PICK_ORDER,
    "lapis_ore": STONE_OR_BETTER_PICK_ORDER,
    "deepslate_lapis_ore": STONE_OR_BETTER_PICK_ORDER,
    "gold_ore": IRON_OR_BETTER_PICK_ORDER,
    "deepslate_gold_ore": IRON_OR_BETTER_PICK_ORDER,
    "raw_gold_block": IRON_OR_BETTER_PICK_ORDER,
    "redstone_ore": IRON_OR_BETTER_PICK_ORDER,
    "deepslate_redstone_ore": IRON_OR_BETTER_PICK_ORDER,
    "diamond_ore": IRON_OR_BETTER_PICK_ORDER,
    "deepslate_diamond_ore": IRON_OR_BETTER_PICK_ORDER,
    "emerald_ore": IRON_OR_BETTER_PICK_ORDER,
    "deepslate_emerald_ore": IRON_OR_BETTER_PICK_ORDER,
    "ancient_debris": DIAMOND_OR_BETTER_PICK_ORDER,
}

_ORE_PRIORITY: dict[str, int] = {
    "diamond_ore": 0, "deepslate_diamond_ore": 0,
    "ancient_debris": 0,
    "emerald_ore": 1, "deepslate_emerald_ore": 1,
    "gold_ore": 2, "deepslate_gold_ore": 2, "raw_gold_block": 2, "nether_gold_ore": 2,
    "iron_ore": 3, "deepslate_iron_ore": 3, "raw_iron_block": 3,
    "lapis_ore": 4, "deepslate_lapis_ore": 4,
    "redstone_ore": 5, "deepslate_redstone_ore": 5,
    "coal_ore": 6, "deepslate_coal_ore": 6,
    "copper_ore": 7, "deepslate_copper_ore": 7, "raw_copper_block": 7,
    "nether_quartz_ore": 7,
}

_BLOCK_TO_ORE_CAT: dict[str, str] = {
    b: cat for cat in ORE_CATEGORIES for b in CATEGORY_BLOCKS.get(cat, ())
}
_ORE_PRODUCTS: dict[str, str] = {
    "iron_ore": "raw_iron", "copper_ore": "raw_copper", "gold_ore": "raw_gold",
    "coal_ore": "coal", "diamond_ore": "diamond", "emerald_ore": "emerald",
    "lapis_ore": "lapis_lazuli", "redstone_ore": "redstone",
    "nether_gold_ore": "gold_nugget", "nether_quartz_ore": "quartz", "ancient_debris": "ancient_debris",
    "raw_iron_block": "raw_iron_block", "raw_copper_block": "raw_copper_block", "raw_gold_block": "raw_gold_block",
}
_ANY_ORE_DROPS = frozenset(_ORE_PRODUCTS.values()) | _BLOCK_TO_ORE_CAT.keys()
_HAZARD_FLUIDS = MINE_FLUIDS | {"kelp", "kelp_plant", "seagrass", "tall_seagrass"}
_OPEN_AIR = AIR - {"void_air"}
_DRY_SUPPORT = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | frozenset(_BLOCK_TO_ORE_CAT) | {
    "bedrock", "obsidian", "basalt", "blackstone",
}
_FALLING = frozenset({
    "sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel", "pointed_dripstone",
    "anvil", "chipped_anvil", "damaged_anvil",
})
_FACES: tuple[Cell, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_VEIN_NEIGHBORS = tuple(offset for offset in product((-1, 0, 1), repeat=3) if any(offset))
_STOP_ON = ("hurt", "death")
_STOP_CODES = frozenset({"interrupted", "void_risk", "dead", "not_connected", "wrong_server", "death_loop_cooldown"})
_WALK_MISSES = frozenset((*NAV_FAIL_CODES, "timeout", "not_loaded", "not_ready", "replan"))
_LANDING_TOLERANCE = 0.19
_RECOVERABLE_DIG_CODES: frozenset[str] = frozenset({
    "out_of_reach", "dig_unconfirmed", "protected_region", "not_loaded",
    "no_los", "los_blocked", "cannot_dig", "timeout", "stalled", "replan",
})


def is_ore_block(name: Any) -> bool:
    return bare(name).strip().lower() in _BLOCK_TO_ORE_CAT


def ore_category(name: Any) -> Optional[str]:
    return _BLOCK_TO_ORE_CAT.get(bare(name).strip().lower())


def ores_for_dimension(dimension: str = "overworld") -> tuple[str, ...]:
    dim = bare(dimension).strip().lower() or "overworld"
    if "nether" in dim:
        return NETHER_ALL_ORES
    if "end" in dim:
        return ()
    return OVERWORLD_ALL_ORES


def required_picks_for_ore(block_name_raw: Any) -> tuple[str, ...]:
    b = bare(block_name_raw).strip().lower()
    return ORE_MIN_PICKS.get(b, ())


def _has_usable_pick(state: "State", pick: str) -> bool:
    if state.count(pick) < 1:
        return False
    inv = getattr(state, "inventory", None) or {}
    held = inv.get("held") if isinstance(inv, Mapping) else None
    items = inv.get("items") if isinstance(inv, Mapping) else ()
    entries = [e for e in (held, *(items or ())) if isinstance(e, Mapping) and bare(e.get("name")) == pick]
    if not entries:
        return True
    for entry in entries:
        dur = entry.get("durability")
        if isinstance(dur, (list, tuple)) and len(dur) == 2 and isinstance(dur[0], int) and not isinstance(dur[0], bool):
            if dur[0] > 0:
                return True
        else:
            return True
    return False


def pickaxe_for_ore(state: "State", block_name_raw: Any) -> Optional[str]:
    """返回背包中可合规挖掘该矿石且不会挖碎的最优镐；镐级不足（挖不动）返回 `None`。"""
    allowed = required_picks_for_ore(block_name_raw)
    if not allowed:
        return None
    for pick in allowed:
        if _has_usable_pick(state, pick):
            return pick
    return None


def can_mine_ore(state: "State", block_name_raw: Any) -> bool:
    return pickaxe_for_ore(state, block_name_raw) is not None


def _state_snap(state: Any) -> dict:
    snap = getattr(state, "snapshot", None)
    if callable(snap):
        data = snap()
        if isinstance(data, Mapping):
            return dict(data)
    st = getattr(state, "st", None)
    return dict(st) if isinstance(st, Mapping) else {}


def record_ore_observations(
    state: "State",
    blocks: Iterable[Mapping[str, Any]],
    *,
    dimension: Optional[str] = None,
    origin: Any = None,
) -> int:
    """将扫描见到的所有矿石（含当前镐级挖不动的矿）统一写入 `WorldResourceMemo` 台账。"""
    dim = ledger_dimension(state, dimension)
    memo = memo_for(state)
    stance = origin if origin is not None else _state_snap(state)
    added = 0
    for entry in blocks or ():
        if not isinstance(entry, Mapping):
            continue
        bname = bare(entry.get("name")).strip().lower()
        cat = _BLOCK_TO_ORE_CAT.get(bname)
        raw_pos = entry.get("pos")
        if not cat or not isinstance(raw_pos, (list, tuple)) or len(raw_pos) < 3:
            continue
        try:
            cell = block_cell(raw_pos)
            dist = entry.get("dist")
            if not (isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(float(dist))):
                try:
                    dist = eye_to_block_dist(stance, cell)
                except Exception:
                    dist = None
            memo.record_seen(cat, bname, cell, dimension=dim, dist=dist)
            added += 1
        except Exception:
            continue
    return added


def query_harvestable_memo_ores(
    state: "State",
    categories: Collection[str],
    *,
    dimension: Optional[str] = None,
    max_dist: float = 48.0,
    excluded: Collection[Sequence[int]] = (),
    origin: Any = None,
) -> list[tuple[str, Cell]]:
    """查询台账中此前记下、且当前镐级已足够开采的矿石坐标，按距离从近到远返回 `[(block_name, cell), ...]`。"""
    dim = ledger_dimension(state, dimension)
    memo = memo_for(state)
    stance = origin if origin is not None else _state_snap(state)
    raw_pos = stance.get("pos") if isinstance(stance, Mapping) else stance
    pos3: Optional[tuple[float, float, float]] = None
    if isinstance(raw_pos, Sequence) and not isinstance(raw_pos, (str, bytes)) and len(raw_pos) >= 3:
        try:
            pos3 = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        except (TypeError, ValueError):
            pos3 = None
    excl_set = {(int(c[0]), int(c[1]), int(c[2])) for c in excluded if isinstance(c, Sequence) and len(c) >= 3}
    ranked: list[tuple[float, str, Cell]] = []
    seen_cells: set[Cell] = set()
    for cat in categories:
        for entry in memo.query(cat, dimension=dim, origin=stance):
            if entry.status in ("depleted", "protected", "unreachable"):
                continue
            cell = entry.pos
            if cell in seen_cells or cell in excl_set or ore_drift_cooling(state, cell, dim):
                continue
            bname = bare(entry.block).strip().lower()
            if not bname:
                defaults = CATEGORY_BLOCKS.get(cat, ())
                bname = defaults[0] if defaults else ""
            if not bname or not can_mine_ore(state, bname):
                continue
            dist = math.dist(pos3, (cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5)) if pos3 is not None else 0.0
            if pos3 is not None and dist > float(max_dist):
                continue
            seen_cells.add(cell)
            ranked.append((dist, bname, cell))
    ranked.sort(key=lambda row: row[0])
    return [(bname, cell) for _, bname, cell in ranked]


def verify_or_deplete_memo_ore(
    ex: "Executor",
    state: "State",
    pos: Sequence[int],
    *,
    expected_names: Collection[str],
    category: str,
    dimension: Optional[str] = None,
) -> bool:
    """回访台账矿点时核验矿块是否仍在；若已被挖走或消失则立即标记 `depleted`。"""
    dim = ledger_dimension(state, dimension)
    cell = block_cell(pos)
    allowed = {bare(n).strip().lower() for n in expected_names}
    try:
        if has_mining_view(ex):
            card_hit("C-532", "台账回访限定短龄区块段证据")
        actual = mining_name(ex, cell, dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S, strict=True)
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return False
        raise
    if actual in allowed:
        return True
    memo_for(state).mark_depleted(cell, dimension=dim, category=category)
    voxel_cache_for(state).invalidate(list(cell), dimension=dim)
    return False


def _ore_evidence(
    ex: "Executor", cell: Cell, dimension: str, probe_cells: Iterable[Cell],
) -> tuple[tuple[Cell, ...], dict[Cell, dict], dict[Cell, dict]]:
    faces = tuple(_neighbors(cell))
    if not has_mining_view(ex):
        return faces, mining_blocks(ex, (cell, *faces), force=True), {}
    # Shared snapshot: only the visibility and clearance checks consume opaque markers.
    snapshot = section_mining_blocks(
        ex, chain(faces, probe_cells), dimension=dimension, max_age_s=MINING_PROBE_MAX_AGE_S, opaque=True,
    )
    if snapshot:
        card_hit("C-532", "矿面、站位与矿石视线共用一次短龄地形预读")
    evidence = mining_blocks(ex, faces, dimension=dimension, max_age_s=MINING_PROBE_MAX_AGE_S, snapshot=snapshot)
    # The target's exact identity and hand-specific harvest flag are not terrain geometry.
    try:
        target = get_block_snapshot(ex.client, cell, force=True, dimension=dimension)
    except ApiError as exc:
        if not _is_local_block_error(exc):
            raise
        target = {}
    evidence[cell] = target
    return faces, evidence, snapshot


def _mine_reachable_in_place(
    ex: "Executor",
    state: "State",
    *,
    blocks: Optional[Iterable[Mapping[str, Any]]] = None,
    scan_radius: int = 8,
    max_mine: int = 4,
    dimension: Optional[str] = None,
    excluded: Collection[Sequence[int]] = (),
    target_ores: Collection[str] = (),
    skip_target_ores: bool = True,
    allow_scan: bool = False,
    excluded_bonus_ores: Collection[str] = (),
) -> Generator[dict, None, int]:
    """Reachable-only, collect-in-place behavior for the original callers."""
    st = _state_snap(state)
    if st.get("alive") is False:
        return 0
    dim = ledger_dimension(state, dimension)
    cur_pos = st.get("pos") or getattr(state, "pos", None)
    stance = st if st.get("pos") is not None else cur_pos

    raw_rows: list[Mapping[str, Any]] = list(blocks) if blocks is not None else []
    if blocks is None and allow_scan:
        ore_types = ores_for_dimension(dim)
        find_fn = getattr(getattr(ex, "client", None), "find_blocks", None)
        if ore_types and callable(find_fn):
            try:
                found = find_fn(types=list(ore_types), radius=max(1, int(scan_radius)), limit=24) or {}
            except ApiError as exc:
                if exc.code in ("dead", "not_connected", "wrong_server", "death_loop_cooldown"):
                    raise
                found = {}
            if isinstance(found, Mapping):
                raw_rows = [b for b in (found.get("blocks") or ()) if isinstance(b, Mapping)]
                voxel_cache_for(state).ingest_find_blocks(found, dimension=dim, client=ex.client)

    if not raw_rows:
        return 0

    # 无条件把见到的所有矿（包括当前镐级挖不动的矿）全部记入台账
    record_ore_observations(state, raw_rows, dimension=dim, origin=stance)

    if max_mine <= 0 or _status_hazard(st):
        return 0

    skip_set = {bare(t).strip().lower() for t in target_ores} if skip_target_ores else set()
    skip_set.update(bare(name).strip().lower() for name in excluded_bonus_ores)
    excl_set = {(int(c[0]), int(c[1]), int(c[2])) for c in excluded if isinstance(c, Sequence) and len(c) >= 3}
    memo = memo_for(state)
    vc = voxel_cache_for(state)
    cur_cell = block_cell(cur_pos) if isinstance(cur_pos, Sequence) and len(cur_pos) >= 3 else None

    candidates: list[tuple[int, float, str, Cell]] = []
    use_view = has_mining_view(ex)
    seen_cells: set[Cell] = set()
    for row in raw_rows:
        bname = bare(row.get("name")).strip().lower()
        raw_pos = row.get("pos")
        if not bname or bname not in _BLOCK_TO_ORE_CAT or bname in skip_set:
            continue
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) < 3:
            continue
        cell = block_cell(raw_pos)
        if cell in seen_cells or cell in excl_set:
            continue
        seen_cells.add(cell)
        if cur_pos is not None and under_feet(cur_pos, cell):
            continue
        if ore_drift_cooling(state, cell, dim) or (
            cur_cell is not None and vc.is_unreachable("ore_ledger", cell, dimension=dim, stance_cell=cur_cell)
        ):
            continue
        if memo.is_blocked(cell, dimension=dim, category=_BLOCK_TO_ORE_CAT[bname]):
            continue
        # 镐级不足（挖不动）：不挖，留在台账里等升级镐后再来挖！
        if pickaxe_for_ore(state, bname) is None:
            continue
        if stance is None:
            continue
        if not use_view and not can_reach_block(ex, stance, list(cell), reach=DIG_EYE_REACH):
            continue
        candidates.append((_ORE_PRIORITY.get(bname, 9), eye_to_block_dist(stance, cell), bname, cell))
    if candidates and use_view:
        candidates = [row for row in candidates if row[1] <= DIG_EYE_REACH]
        corridors = {c for _, _, _, cell in candidates for c in _line_cells(stance, cell)}
        rays = section_mining_blocks(
            ex, corridors, dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S, need_props=False, opaque=corridors,
        )
        candidates = [row for row in candidates
                      if can_reach_block(ex, stance, row[3], reach=DIG_EYE_REACH, cache=rays)]

    if not candidates:
        return 0

    # Fresh evidence before and after equipping also rules out replacement ores.
    def inspect(st_now: dict, cell: Cell) -> Mapping[str, Any]:
        pos_now = st_now.get("pos") or cur_pos
        if _cell(pos_now) is None or under_feet(pos_now, cell) or cell in _floor(feet_pos(pos_now)):
            return {}
        stance_now = st_now if st_now.get("pos") is not None else pos_now
        faces, evidence, snapshot = _ore_evidence(ex, cell, dim, _reach_cells(stance_now, cell, DIG_EYE_REACH))
        block = evidence.get(cell, {})
        if (_dry(block) and all(_dry(evidence.get(face, {})) for face in faces)
                and _reach(ex, stance_now, cell, DIG_EYE_REACH, evidence, snapshot=snapshot)):
            return block
        return {}

    epoch, scope = ex._preempt_epoch, state.world_scope()
    st_now = st

    candidates.sort(key=lambda item: (item[0], item[1]))
    mined = 0
    # Walking up to these ores may have picked up loose terrain drops.
    state.invalidate_inventory()
    for _, _, bname, cell in candidates:
        if mined >= max_mine:
            break
        pick = pickaxe_for_ore(state, bname)
        if pick is None:
            continue
        before = st_now
        st_now = state.refresh_status(ex.client, max_age_s=0)
        if (_hurt(before, st_now) or st_now.get("alive") is False or state.world_scope() != scope
                or _status_dimension(st_now, dim) != dim or _status_hazard(st_now)
                or _preempted(ex, state, epoch)):
            break
        block = inspect(st_now, cell)
        cat = _BLOCK_TO_ORE_CAT[bname]
        actual_name = _name(block)
        if actual_name != bname:
            if actual_name and actual_name not in _BLOCK_TO_ORE_CAT:
                memo.mark_depleted(cell, dimension=dim, category=cat)
            continue
        held = bare((((getattr(state, "inventory", None) or {}).get("held") or {}).get("name")) or ((st_now.get("held") or {}).get("name")))
        if held != pick and hasattr(ex, "equip"):
            try:
                res_eq = ex.equip(pick, slot="hand", stop_on=_STOP_ON)
            except (Replan, ApiError) as exc:
                code, extra = failure(exc)
                yield rec("equip", item=pick, slot="hand", reason="opportunistic_ore", error_code=code)
                if _interrupted(exc, code, extra):
                    raise
                continue
            yield rec("equip", res_eq, item=pick, slot="hand", reason="opportunistic_ore")
            _check_receipt(res_eq)
            after_equip = state.refresh_status(ex.client, max_age_s=0)
            if (_hurt(st_now, after_equip) or after_equip.get("alive") is False
                    or state.world_scope() != scope or _status_dimension(after_equip, dim) != dim
                    or _status_hazard(after_equip) or _preempted(ex, state, epoch)):
                break
            st_now = after_equip
            block = inspect(st_now, cell)
            if _name(block) != bname:
                continue
        if block.get("diggable") is False or block.get("harvest_tool_ok") is False:
            continue
        state.refresh_inventory(ex.client)
        product = _ORE_PRODUCTS.get(bname.removeprefix("deepslate_"), bname)
        ready_stance = yield from ensure_ore_pickup_space(ex, state, product, st_now, epoch=epoch, scope=scope)
        if ready_stance is not st_now:
            st_now = ready_stance
            block = inspect(st_now, cell)
            if _name(block) != bname or block.get("diggable") is False or block.get("harvest_tool_ok") is False:
                continue
        if state.world_scope() != scope or _preempted(ex, state, epoch):
            break
        try:
            res_dig = ex.dig(list(cell), collect=True, stop_on=_STOP_ON)
        except (Replan, ApiError) as exc:
            code, extra = failure(exc)
            yield rec("dig", pos=list(cell), collect=True, item=bname, reason="opportunistic_ore", error_code=code)
            if _interrupted(exc, code, extra):
                raise
            if code == "protected_region":
                memo.mark_protected(cell, dimension=dim, category=cat, block=bname)
            elif code in _RECOVERABLE_DIG_CODES and cur_cell is not None:
                vc.mark_unreachable("ore_ledger", cell, dimension=dim, stance_cell=cur_cell)
        else:
            yield rec("dig", res_dig, pos=list(cell), collect=True, item=bname, reason="opportunistic_ore")
            _check_receipt(res_dig)
            vc.invalidate(list(cell), dimension=dim)
            memo.mark_depleted(cell, dimension=dim, category=cat)
            state.refresh_inventory(ex.client)
            mined += 1

        before = st_now
        st_now = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or _preempted(ex, state, epoch) or _hurt(before, st_now)
                or st_now.get("alive") is False or _status_dimension(st_now, dim) != dim):
            raise Replan("interrupted: 顺手采矿期间受伤、死亡、切换维度或被抢占")
        if not _safe_status(st_now, dim, grounded=False):
            raise Replan("顺手采矿后矿道站位不再安全")
        expected = feet_pos(before if before.get("pos") is not None else cur_pos)
        if not _at(st_now, expected):
            _check_local_ore_drift(ex, st_now, dim, expected)
            break

    return mined


def _cell(pos: Any) -> Cell | None:
    try:
        return block_cell(pos)
    except Replan:
        return None


def _name(block: Mapping[str, Any]) -> str:
    return bare(block.get("name")).strip().lower()


def _neighbors(cell: Cell, offsets: Iterable[Cell] = _FACES) -> Iterator[Cell]:
    x, y, z = cell
    return ((x + dx, y + dy, z + dz) for dx, dy, dz in offsets)


def _occupied_span(low: float, high: float) -> range:
    """Cells whose interior overlaps [low, high]; touching a face is not a collision."""
    def snap(value: float) -> float:
        nearest = round(value)
        return float(nearest) if abs(value - nearest) <= 1e-9 else value

    low, high = snap(low), snap(high)
    span = math.floor(low), math.ceil(high)
    if span != (math.floor(low - 0.0001), math.ceil(high + 0.0001)):
        card_hit("C-1486", "脚底 0.6 宽包络只贴住台阶立面时按实际重叠取格，干燥踏格不再被邻格岩体否决")
    return range(*span)


def _footprint(src: Point3, dest: Point3) -> Iterator[Cell]:
    # Sweep the 0.6-wide player box, including off-center entry and return; a box
    # that only touches a face does not collide with the cell behind it.
    x, y, z = src
    xx, _, zz = dest
    return ((bx, math.floor(y), bz)
            for bx in _occupied_span(min(x, xx) - 0.3, max(x, xx) + 0.3)
            for bz in _occupied_span(min(z, zz) - 0.3, max(z, zz) + 0.3))


def _floor(pos: Point3) -> set[Cell]:
    return {(x, y - 1, z) for x, y, z in _footprint(pos, pos)}


def _dry(block: Mapping[str, Any]) -> bool:
    return _name(block) not in ("", "void_air", OCCLUDED) and not matches_fluid(block, _HAZARD_FLUIDS)


def _open(block: Mapping[str, Any]) -> bool:
    return _name(block) in _OPEN_AIR and not matches_fluid(block, _HAZARD_FLUIDS)


def _fill(
    ex: "Executor", evidence: dict[Cell, dict], cells: Iterable[Cell], *, force: bool = False,
    snapshot: Mapping[Cell, dict] | None = None,
) -> None:
    missing = set(cells) - evidence.keys()
    if missing:
        evidence.update(mining_blocks(ex, missing, force=force, max_age_s=MINING_PROBE_MAX_AGE_S, snapshot=snapshot))


def _edge_geometry(
    src: Point3, dest: Point3, *, single_step: bool = False,
) -> tuple[set[Cell], set[Cell], set[Cell]] | None:
    here, there = block_cell(src), block_cell(dest)
    horizontal = abs(here[0] - there[0]) + abs(here[2] - there[2])
    height = abs(here[1] - there[1])
    if horizontal > 1 or max(abs(src[1] - here[1]), abs(dest[1] - there[1])) > 0.05:
        return None
    if height:
        if (not single_step or height != 1 or horizontal != 1
                or any(c != here for c in _footprint(src, src))
                or any(c != there for c in _footprint(dest, dest))):
            return None
        lower, upper = (here, there) if here[1] < there[1] else (there, here)
        x, y, z = lower
        xx, yy, zz = upper
        # The lower column needs extra headroom for the step up or down.
        body = {lower, (x, y + 1, z), (x, y + 2, z), upper, (xx, yy + 1, zz)}
        floor = {(x, y - 1, z), (xx, yy - 1, zz)}
    else:
        feet = set(_footprint(src, dest))
        body = feet | {(x, y + 1, z) for x, y, z in feet}
        floor = {(x, y - 1, z) for x, y, z in feet}
    shell = {n for c in body for n in _neighbors(c)} - body - floor
    return body, floor, shell


def _allowed_lava_source(ex: "Executor", cell: Cell, block: dict, allowed: Collection[Cell]) -> bool:
    if cell not in allowed or _name(block) != "lava":
        return False
    if "level" not in (block.get("properties") or {}):
        # Section evidence can identify lava without exposing its liquid level.
        block = mining_block(ex, cell, force=True, snapshot={})
    return _name(block) == "lava" and is_lava_bucket_source("lava", block.get("properties"))


def _check_dry_edge(
    ex: "Executor", geometry: tuple[set[Cell], set[Cell], set[Cell]], evidence: dict[Cell, dict], *,
    force: bool, snapshot: Mapping[Cell, dict] | None, receding: Collection[Cell] = (),
    allowed_lava_sources: Collection[Cell] = (),
) -> set[Cell] | None:
    body, floor, shell = geometry
    if snapshot and any(
        c not in evidence and (block := snapshot.get(c)) is not None and block.get("name") == OCCLUDED
        for c in body
    ):
        card_hit("C-716", "矿道净空被遮蔽格阻挡，跳过逐格复核")
        return None
    volume = body | floor
    _fill(ex, evidence, volume, force=force, snapshot=snapshot)
    if (any(_name(evidence.get(c, {})) not in _OPEN_AIR for c in body)
            or any(_name(evidence.get(c, {})) not in _DRY_SUPPORT
                   and not (c in receding and _open(evidence.get(c, {}))) for c in floor)):
        return None
    _fill(ex, evidence, shell, force=force, snapshot=snapshot)
    return floor if (
        all(_dry(evidence.get(c, {})) for c in volume)
        and all(_dry(block := evidence.get(c, {})) or _allowed_lava_source(ex, c, block, allowed_lava_sources)
                for c in shell)
    ) else None


def _dry_edge(
    ex: "Executor", src: Point3, dest: Point3, evidence: dict[Cell, dict], *,
    force: bool = False, single_step: bool = False, recover_drift: bool = False,
    allowed_lava_sources: Collection[Cell] = (),
) -> set[Cell] | None:
    """Prove full footing and headroom; only shell faces may contain an allowed source."""
    if (geometry := _edge_geometry(src, dest, single_step=single_step)) is None:
        return None
    snapshot = None
    if has_mining_view(ex):
        cells = set.union(*geometry) - evidence.keys()
        snapshot = section_mining_blocks(ex, cells, force=force, max_age_s=MINING_PROBE_MAX_AGE_S, opaque=geometry[0])
    receding = ()
    if recover_drift and src[1] == dest[1]:
        start_floor, dest_floor = _floor(src), _floor(dest)
        if start_floor & dest_floor:
            # Only retreat from an overhanging edge while still supported by the return floor.
            receding = start_floor - dest_floor
    return _check_dry_edge(ex, geometry, evidence, force=force, snapshot=snapshot, receding=receding,
                           allowed_lava_sources=allowed_lava_sources)


def _status_hazard(st: Mapping[str, Any], *, hostile_clearance: float | None = 8.0) -> bool:
    hostile = st.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, Mapping) else None
    return (any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
            or (hostile_clearance is not None and type(dist) in (int, float) and dist < hostile_clearance))


def _safe_status(st: Mapping[str, Any], dim: str, *, grounded: bool, hostile_clearance: float | None = 8.0) -> bool:
    return (_cell(st.get("pos")) is not None and _status_dimension(st, dim) == dim
            and st.get("alive") is not False and st.get("ready") is not False
            and (st.get("on_ground") is True if grounded else st.get("on_ground") is not False)
            and not _status_hazard(st, hostile_clearance=hostile_clearance))


def _status_dimension(st: Mapping[str, Any], fallback: str) -> str:
    return bare(st.get("dimension") or fallback).strip().lower()


def _hurt(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    hp, new_hp = before.get("health"), after.get("health")
    return (before.get("last_death") != after.get("last_death")
            or (type(hp) in (int, float) and type(new_hp) in (int, float) and new_hp < hp))


def _preempted(ex: "Executor", state: "State", epoch: int) -> bool:
    return ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent"


def _at(st: Mapping[str, Any], pos: Point3) -> bool:
    return _cell(st.get("pos")) == block_cell(pos) and math.dist(st["pos"], pos) <= _LANDING_TOLERANCE


def _check_local_ore_drift(ex: "Executor", st: Mapping[str, Any], dim: str, expected: Point3) -> None:
    """Allow an in-place dig to stop on a freshly verified nearby landing."""
    dry = False
    if _safe_status(st, dim, grounded=True):
        current = feet_pos(st)
        src, dest = block_cell(expected), block_cell(current)
        if src[1] == dest[1] and math.dist(expected, current) <= 1.0:
            dry = _dry_edge(ex, current, current, {}, force=True) is not None
        else:
            from .mine_return import _dry_reentry_cells, _stair_edge, is_in_known_mine

            # Reentry verifies descending stair geometry, even if pickup moved uphill.
            uphill = dest[1] > src[1]
            upper, lower = (dest, src) if uphill else (src, dest)
            rise = upper[1] - lower[1]
            horizontal = abs(dest[0] - src[0]) + abs(dest[2] - src[2])
            if rise == 1 and _stair_edge(upper, lower):
                dry = _dry_reentry_cells(ex, upper, (lower,))
                if dry and uphill:
                    card_hit("C-662", "顺采后退上一级，复核矿阶干燥承重后保留已采数量")
            elif (dim == "overworld" and rise <= 3 and horizontal <= 4
                  and is_in_known_mine(ex.state, current, recorded_only=True)):
                dry = _dry_edge(ex, current, current, {}, force=True) is not None
                if dry and (rise > 2 or horizontal > 2):
                    card_hit("C-758", "顺采偏移至扩展范围内的已知矿梯，鲜查干燥承重后保留本趟")
                elif dry:
                    card_hit("C-740", "顺采偏移至两格内已知矿道，鲜查干燥承重后保留本趟")
    if not dry:
        raise _OreLandingMiss("顺手采矿后未确认邻近矿道站位安全")
    card_hit("C-599", "原位顺采偏移后确认干燥落脚，保留已采数量并停手")


def _line_cells(st: Mapping[str, Any] | Point3, cell: Cell) -> Iterator[Cell]:
    return (c for c in voxel_line_cells(eye_pos(st), block_center(cell)) if c != cell)


def _reach_cells(st: Mapping[str, Any] | Point3, cell: Cell, reach: float) -> Iterable[Cell]:
    return sight_envelope(st, cell) if eye_to_block_dist(st, cell) <= reach else ()


def _reach(
    ex: "Executor", st: Mapping[str, Any] | Point3, cell: Cell, reach: float, evidence: dict[Cell, dict],
    *, snapshot: Mapping[Cell, dict] | None = None,
) -> bool:
    if eye_to_block_dist(st, cell) > reach:
        return False
    dim = st.get("dimension") if isinstance(st, Mapping) else None
    if snapshot is None:
        snapshot = section_mining_blocks(
            ex, (c for c in sight_envelope(st, cell) if c not in evidence),
            dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S, opaque=True,
        )

    def read_block(c: Cell) -> dict:
        if (block := snapshot.get(c)) is not None and block.get("name") == OCCLUDED:
            card_hit("C-716", "矿石视线遇到遮蔽格，跳过逐格复核")
            # Keep the marker out of evidence shared with later safety checks.
            return {"name": OCCLUDED, "partial": True}
        try:
            return mining_block(ex, c, dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S, strict=True, snapshot=snapshot)
        except ApiError as exc:
            if not _is_local_block_error(exc):
                raise
            return {}

    return can_reach_block(ex, st, cell, reach=reach, passable=_OPEN_AIR, reject_waterlogged=True,
                           cache=evidence, read_block=read_block)


def _mining_reach(
    ex: "Executor", st: Mapping[str, Any], cell: Cell, reach: float, evidence: dict[Cell, dict],
    *, snapshot: Mapping[Cell, dict] | None = None,
) -> bool:
    pos = feet_pos(st)
    return (not under_feet(pos, cell) and cell not in _floor(pos)
            and (st.get("sneaking") is not True or eye_to_block_dist(st, cell, sneaking=False) <= reach)
            and _reach(ex, st, cell, reach, evidence, snapshot=snapshot))


def _near_ore_pickup(here: Cell, ore: Cell) -> bool:
    # Aim range is not pickup range; a diagonal can still be behind a wall.
    return abs(here[0] - ore[0]) + abs(here[2] - ore[2]) <= 1 and abs(here[1] - ore[1]) <= 1


def _plan_route(
    ex: "Executor", st: dict, goal: Callable[[dict, dict[Cell, dict]], bool], *, origin: Point3,
    radius: float, steps: int, aim: Cell, reach: float = 0.0, forbidden_floor: Cell | None = None,
    evidence: dict[Cell, dict] | None = None, blocked_step: Cell | None = None,
    allowed_treads: Collection[Cell] | None = None,
) -> list[Point3] | None:
    """Find a shortest supported level route within the cardinal step budget."""
    start = feet_pos(st)
    src, origin_cell = block_cell(start), block_cell(origin)
    if evidence is None:
        evidence = {}
    parents: dict[Cell, Cell] = {}
    depths = {src: 0}
    use_view = has_mining_view(ex)
    # A point in reach can save at most reach * sqrt(2) cardinal steps.
    slack = math.ceil(reach * math.sqrt(2))

    def estimate(cell: Cell) -> int:
        return max(0, abs(cell[0] - aim[0]) + abs(cell[2] - aim[2]) - slack)

    distance = estimate(src)
    pending = [(distance, distance, src)]
    while pending:
        cost, distance, here = heappop(pending)
        depth = cost - distance
        if depth != depths[here]:
            continue
        pos = start if here == src else origin if here == origin_cell else foot_center(here)
        if goal(st if here == src else {**st, "pos": pos}, evidence):
            path = []
            while here != src:
                path.append(origin if here == origin_cell else foot_center(here))
                here = parents[here]
            path.reverse()
            return path
        if depth == steps:
            continue
        x, y, z = here
        corridors = []
        for dx, dz in CARDINALS:
            dest = x + dx, y, z + dz
            if here == src and dest == blocked_step:
                continue
            if allowed_treads is not None and dest not in allowed_treads:
                continue
            guess = estimate(dest)
            if depth + 1 + guess > steps or depth + 1 >= depths.get(dest, steps + 1):
                continue
            end = origin if dest == origin_cell else foot_center(dest)
            if math.dist(origin, end) > radius:
                continue
            geometry = _edge_geometry(pos, end)
            if geometry is not None:
                corridors.append((dest, guess, geometry))
        snapshot = None
        if use_view and corridors:
            cells = {c for _, _, geometry in corridors for part in geometry for c in part} - evidence.keys()
            body_cells = {c for _, _, geometry in corridors for c in geometry[0]}
            snapshot = section_mining_blocks(ex, cells, max_age_s=MINING_PROBE_MAX_AGE_S, opaque=body_cells)
        for dest, guess, geometry in corridors:
            floor = _check_dry_edge(ex, geometry, evidence, force=False, snapshot=snapshot)
            if floor is not None and forbidden_floor not in floor:
                depths[dest], parents[dest] = depth + 1, here
                heappush(pending, (depth + 1 + guess, guess, dest))
    return None


def _interrupted(exc: BaseException, code: str, extra: Mapping[str, Any]) -> bool:
    return (isinstance(exc, EnvBlocked) or code in _STOP_CODES or "抢占" in str(exc)
            or bool(extra.get("dimension_changed") or extra.get("interrupted_by"))
            or extra.get("cause") in ("hurt", "death", "stop"))


def _check_receipt(receipt: Mapping[str, Any]) -> None:
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("interrupted: 顺手采矿动作被中断或切换维度")


class OrePickupFull(EnvBlocked):
    def __init__(self, item: str):
        super().__init__(
            f"背包已满，无法拾取 {item}；先清包腾出一格再采同一矿脉",
            missing_predicate="iron_pickup_space", searched_volume="已同步背包",
            wake_on="inventory_changed",
        )


def ensure_ore_pickup_space(ex: Executor, state: State, item: str, st: dict, *,
                            epoch: int, scope: tuple[str, int, int]) -> Generator[dict, None, dict]:
    """With a synced bag, make space for one ore drop without leaving the observed stance."""
    if not full_without_pickup_stack(state, (item,)):
        return st
    dim = scope[0]
    origin = feet_pos(st)
    hurt_at = state.last_hurt_at

    def check_context(now: dict) -> None:
        if (state.world_scope() != scope or _preempted(ex, state, epoch) or state.in_safe_mode
                or state.last_hurt_at > hurt_at or _hurt(st, now)):
            raise Replan("interrupted: 采矿清包期间受伤、世界变化或被抢占")

    def safe_footing(now: dict) -> bool:
        return (_safe_status(now, dim, grounded=True) and _at(now, origin)
                and dry_footing(ex, block_cell(origin), _DRY_SUPPORT, allow_cover=True, surface=dim == "overworld"))

    check_context(st)
    if not safe_footing(st):
        card_hit("C-813", "背包已满且未确认干地承重，不丢杂物也不挖矿")
        raise OrePickupFull(item)
    check_context(st)
    now = st
    for aggressive in (False, True):
        if aggressive:
            if not full_without_pickup_stack(state, (item,)):
                break
            now = state.refresh_status(ex.client, max_age_s=0)
            check_context(now)
            if not safe_footing(now):
                raise Replan("interrupted: 采矿清包后未确认原干地站位")
            check_context(now)
            card_hit("C-926", f"常规清包后仍无法拾取 {item}，在原干地按紧急配额清包")
        try:
            for step in drop_junk_in_place(ex, state, target_slots=2, protected=(item,), aggressive=aggressive):
                yield step
                _check_receipt(step["result"])
                now = state.refresh_status(ex.client, max_age_s=0)
                check_context(now)
                if not safe_footing(now):
                    raise Replan("interrupted: 采矿清包后未确认原干地站位")
                check_context(now)
        except DropUnconfirmed:
            # The primitive refreshed /inventory; a reabsorbed drop does not make room.
            pass
    if empty_slot_count(state) is None or full_without_pickup_stack(state, (item,)):
        card_hit("C-813", f"清包后仍无 {item} 拾取空间，保留未挖矿石")
        raise OrePickupFull(item)
    card_hit("C-813", f"采 {item} 前就地清包确认腾出拾取空间")
    return now


class _OreLandingMiss(Replan):
    """A local move ended without a confirmed landing, but was not interrupted."""


def _walk_edge(
    ex: "Executor", state: "State", src: Point3, dest: Point3, *, dim: str, scope: tuple[str, int, int],
    epoch: int, reason: str, forbidden_floor: Cell | None = None, single_step: bool = False,
    recover_drift: bool = False,
) -> Generator[dict, None, set[Cell] | None]:
    before = state.refresh_status(ex.client, max_age_s=0)
    if (not _safe_status(before, dim, grounded=True) or not _at(before, src)
            or state.world_scope() != scope or _preempted(ex, state, epoch)):
        raise Replan("短步移动前离开已确认的安全站位")
    start = feet_pos(before)
    floor = _dry_edge(ex, start, dest, {}, single_step=single_step,
                      force=recover_drift, recover_drift=recover_drift)
    if floor is None or forbidden_floor in floor:
        return None
    if _preempted(ex, state, epoch):
        raise Replan("interrupted: 短步移动被抢占")
    # §4.1: range=0 requests the exact position; a partial landing is not safe.
    pos = list(dest)
    arrived = False
    move_miss = None
    try:
        receipt = ex.move_to(pos=pos, rng=0, retries=0, timeout=5.0, stop_on=_STOP_ON)
    except (ApiError, Replan) as exc:
        code, extra = failure(exc)
        step = rec("move_to", pos=pos, reason=reason, error_code=code)
        if forbidden_floor is not None:
            step["ore_pos"] = forbidden_floor
        yield step
        if _interrupted(exc, code, extra) or code not in _WALK_MISSES:
            raise
        move_miss = exc
    else:
        yield rec("move_to", receipt, pos=pos, reason=reason)
        _check_receipt(receipt)
        arrived = not receipt.get("partial")
    after = state.refresh_status(ex.client, max_age_s=0)
    if (not _safe_status(after, dim, grounded=True) or _hurt(before, after)
            or state.world_scope() != scope or _preempted(ex, state, epoch)):
        raise Replan("短步移动后站位不再安全")
    finish = feet_pos(after)
    if arrived and _at(after, dest):
        stepped = single_step and block_cell(start)[1] != block_cell(dest)[1]
        landing = _dry_edge(ex, start if stepped else finish, finish, {}, single_step=stepped,
                            force=recover_drift)
        if landing is None or forbidden_floor in landing:
            raise _OreLandingMiss("短步移动后无法确认落脚格安全")
        state.invalidate_inventory()
        card_hit("C-237", reason)
        return floor | landing
    if finish != start:
        if move_miss is not None:
            raise Replan("短步移动未确认预定落脚格") from move_miss
        raise _OreLandingMiss("短步移动未确认预定落脚格")
    return None


def ore_drift_cooling(state: State, target: Cell, dim: str) -> bool:
    return voxel_cache_for(state).is_unreachable("ore_drift", target, dimension=dim)


def retreat_ore_drift(
    ex: Executor, state: State, st: dict, anchor: Point3, target: Cell, *,
    dim: str, scope: tuple[str, int, int], epoch: int,
) -> Generator[dict, None, bool]:
    if state.world_scope() != scope or _preempted(ex, state, epoch) or state.in_safe_mode:
        return False
    voxel_cache_for(state).mark_unreachable("ore_drift", target, dimension=dim, ttl_s=60.0)
    if not _safe_status(st, dim, grounded=True):
        return False
    current = feet_pos(st)
    if _at(st, anchor) and _dry_edge(ex, current, current, {}, force=True) is not None:
        return True
    floor = yield from _walk_edge(
        ex, state, current, anchor, dim=dim, scope=scope, epoch=epoch,
        reason="ore_drift_return", single_step=True, recover_drift=True,
    )
    return floor is not None


def _recover_step_drift(
    ex: "Executor", st: dict, dim: str, expected: Point3, trail: list[Point3],
) -> bool:
    current = feet_pos(st)
    evidence: dict[Cell, dict] = {}
    if _dry_edge(ex, current, current, evidence, force=True) is None:
        return False

    here, there = block_cell(current), block_cell(expected)
    if here[1] == there[1]:
        steps = abs(here[0] - there[0]) + abs(here[2] - there[2])
        if steps <= 2:
            anchor = trail[-1]
            path = _plan_route(
                ex, st, lambda status, _: block_cell(status["pos"]) == there, origin=anchor,
                radius=3.0, steps=steps, aim=there, evidence=evidence,
            )
            if path is not None and (path or _dry_edge(ex, current, anchor, evidence, force=True) is not None):
                # Add only proven level edges; _retrace will walk them back to the old trail.
                trail.extend(reversed(path[:-1]))
                trail.append(current)
                card_hit("C-758", "支道开凿后干燥逼近，补齐返程短步后保留已采数量")
                return True
        from .mine_return import is_in_known_mine

        if dim != "overworld" or not is_in_known_mine(ex.state, current, recorded_only=True):
            raise Replan("顺手采矿期间离开已确认的矿道站位")

    # No verified level return edge. Stop on the proven mine landing instead of inventing one.
    _check_local_ore_drift(ex, st, dim, expected)
    trail[:] = [current]
    card_hit("C-758", "支道开凿后落到已核验矿道，原地停手并保留已采数量")
    return True


def _retrace(
    ex: "Executor", state: "State", trail: list[Point3], *,
    dim: str, scope: tuple[str, int, int], epoch: int,
) -> Generator[dict, None, None]:
    while len(trail) > 1:
        floor = yield from _walk_edge(
            ex, state, trail[-1], trail[-2], dim=dim, scope=scope, epoch=epoch, reason="ore_sweep_return",
        )
        if floor is None:
            raise Replan("未能沿干燥路径返回矿道起点")
        trail.pop()


def _dry_walk_floor(
    ex: "Executor", origin: Point3, forbidden_floor: Cell | None, evidence: dict[Cell, dict],
) -> set[Cell] | None:
    floor = _dry_edge(ex, origin, origin, evidence)
    return floor if floor is not None and forbidden_floor not in floor else None


def _plan_dry_walk(
    ex: "Executor", st: dict, target: Cell, *, radius: float, reach: float,
    evidence: dict[Cell, dict], require_pickup: bool = False,
) -> list[Point3] | None:
    origin = feet_pos(st)
    radius = max(0.0, min(radius, 24.0))
    if not reach and target[1] != block_cell(origin)[1]:
        return None
    if reach:
        aligned = (target[0] + 0.5, origin[1], target[2] + 0.5)
        if (eye_to_block_dist(aligned, target, sneaking=st.get("sneaking") is True) > reach
                or eye_to_block_dist(st, target) > radius + reach):
            return None

    def reached(stance: dict, evidence: dict[Cell, dict]) -> bool:
        here = block_cell(stance["pos"])
        if not reach:
            return here == target
        return ((not require_pickup or _near_ore_pickup(here, target))
                and _mining_reach(ex, stance, target, reach, evidence))

    return _plan_route(ex, st, reached, origin=origin, radius=radius, steps=int(radius * 2),
                       aim=target, reach=1.0 if require_pickup else reach,
                       forbidden_floor=target if reach else None, evidence=evidence)


def can_walk_dry_ore_route(
    ex: "Executor", origin: Point3, target: Cell, *, reach: float, max_radius: float,
) -> bool:
    """Estimate reach from a recorded stance without moving or cutting rock."""
    reach = max(0.0, min(reach, DIG_EYE_REACH))
    evidence: dict[Cell, dict] = {}
    if _dry_walk_floor(ex, origin, target if reach else None, evidence) is None:
        card_hit("C-784", "旧井干路预估拒绝不安全的起脚格或作为支撑的目标矿")
        return False
    return _plan_dry_walk(ex, {"pos": origin}, target, radius=max_radius, reach=reach, evidence=evidence) is not None


def walk_dry_ore_route(
    ex: "Executor", state: "State", goal: Sequence[float], *, reach: float = 0.0, max_radius: float = 24.0,
    floor_guard: set[Cell] | None = None, require_pickup: bool = False,
    on_landing: Callable[[Cell, Cell], None] | None = None,
) -> Generator[dict, None, bool]:
    """Walk to a cell or unobstructed eye range, without digging or changing level.

    A clean miss retraces the route. Unsafe displacement or a lost reverse
    edge raises Replan instead of trying another route.
    """
    epoch = ex._preempt_epoch
    st = state.refresh_status(ex.client, max_age_s=0)
    dim = _status_dimension(st, "overworld")
    target = _cell(goal)
    if target is None or not _safe_status(st, dim, grounded=True) or _preempted(ex, state, epoch):
        return False
    scope, origin = state.world_scope(), feet_pos(st)
    reach = max(0.0, min(reach, DIG_EYE_REACH))
    forbidden_floor = target if reach else None
    evidence: dict[Cell, dict] = {}
    floors = _dry_walk_floor(ex, origin, forbidden_floor, evidence)
    if floors is None:
        return False
    path = _plan_dry_walk(ex, st, target, radius=max_radius, reach=reach, evidence=evidence,
                          require_pickup=require_pickup)
    if path is None:
        return False
    trail = [origin]
    for dest in path:
        floor = yield from _walk_edge(
            ex, state, trail[-1], dest, dim=dim, scope=scope, epoch=epoch, reason="ore_route_step",
            forbidden_floor=forbidden_floor,
        )
        if floor is None:
            yield from _retrace(ex, state, trail, dim=dim, scope=scope, epoch=epoch)
            return False
        floors.update(floor)
        trail.append(dest)
    if reach:
        after = state.refresh_status(ex.client, max_age_s=0)
        if (not _safe_status(after, dim, grounded=True) or not _at(after, trail[-1]) or _hurt(st, after)
                or state.world_scope() != scope or _preempted(ex, state, epoch)):
            raise Replan("短步路线终点不再安全")
        if ((require_pickup and not _near_ore_pickup(block_cell(after["pos"]), target))
                or not _mining_reach(ex, after, target, reach, {})):
            yield from _retrace(ex, state, trail, dim=dim, scope=scope, epoch=epoch)
            return False
    if floor_guard is not None:
        floor_guard.update(floors)
    if on_landing is not None:
        for src, dst in pairwise(trail):
            on_landing(block_cell(src), block_cell(dst))
    return True


def _vein_at_cap(cell: Cell, ores: Mapping[Cell, str], attempted: set[Cell], cap: int) -> bool:
    if len(attempted) < cap:
        return False
    category = _BLOCK_TO_ORE_CAT[ores[cell]]
    pending, seen = [cell], {cell}
    while pending:
        here = pending.pop()
        if here in attempted:
            cap -= 1
            if cap == 0:
                return True
        for other in _neighbors(here, _VEIN_NEIGHBORS):
            if other not in seen and _BLOCK_TO_ORE_CAT.get(ores.get(other, "")) == category:
                seen.add(other)
                pending.append(other)
    return False


def _post_dig_blocks(
    ex: "Executor", evidence: ChainMap[Cell, dict], cells: Iterable[Cell], reason: str, *, need_props=False,
) -> None:
    missing = {cell for cell in cells if cell not in evidence}
    if not missing:
        return
    # API §3.4.1: a masked cell can rule out an opening, but cannot prove ore or a dry floor.
    blocks = terrain_blocks(ex.client, missing, reason=reason, opaque=True,
                            max_age_s=MINING_PROBE_MAX_AGE_S, need_props=need_props)
    if any(block.get("name") == OCCLUDED for block in blocks.values()):
        card_hit("C-597", reason)
    evidence.update(blocks)


def _exposed_neighbors(ex: "Executor", cell: Cell, evidence: dict[Cell, dict]) -> Iterator[tuple[Cell, str]]:
    # Keep name-only geometry out of the shared evidence used for dry-route checks.
    probe = ChainMap({}, evidence)
    neighbors = tuple(_neighbors(cell, _VEIN_NEIGHBORS))
    _post_dig_blocks(ex, probe, chain((cell,), neighbors), "矿脉邻格遮蔽，不查埋藏方块")
    if not _open(probe.get(cell, {})):
        return
    ores = [(c, name) for c in neighbors if (name := _name(probe.get(c, {}))) in _BLOCK_TO_ORE_CAT]
    _post_dig_blocks(ex, probe, (face for c, _ in ores for face in _neighbors(c)),
                     "矿脉外围邻面遮蔽，不查埋藏方块")
    for other, name in ores:
        if any(_open(probe.get(face, {})) for face in _neighbors(other)):
            yield other, name


def _pickup_site(ex: "Executor", cell: Cell, y: int, evidence: dict[Cell, dict]) -> Cell | None:
    """Project the drop down its open column, stopping at the first dry support."""
    x, top, z = cell
    if not 0 <= top - y < 4:
        return None
    column = tuple((x, by, z) for by in range(top, y - 2, -1))
    probe = ChainMap({}, evidence)
    _post_dig_blocks(ex, probe, column, "矿石拾取列遮蔽，不查埋藏方块", need_props=_DRY_SUPPORT.__contains__)
    for landing, support in zip(column, column[1:]):
        if not _open(probe.get(landing, {})):
            return None
        floor = probe.get(support, {})
        if _name(floor) in _DRY_SUPPORT and _dry(floor):
            return landing if landing[1] - y <= 2 else None
    return None


def _pickup_route(
    ex: "Executor", st: dict, cell: Cell, *, origin: Point3, radius: float, steps: int,
    evidence: dict[Cell, dict], blocked_step: Cell | None = None,
    allowed_treads: Collection[Cell] | None = None,
) -> list[Point3] | None:
    y = block_cell(st["pos"])[1]
    site = _pickup_site(ex, cell, y, evidence)
    if site is None:
        return None
    center = foot_center(site)
    high = site[1] > y
    exact = (not high and (allowed_treads is None or site in allowed_treads)
             and _dry_edge(ex, center, center, evidence) is not None)

    def pickup(stance: dict, _: dict[Cell, dict]) -> bool:
        here = block_cell(stance["pos"])
        if exact:
            return here == site
        return (abs(here[0] - site[0]) + abs(here[2] - site[2]) == 1
                and math.hypot(stance["pos"][0] - center[0], stance["pos"][2] - center[2]) <= 1.5)

    path = _plan_route(ex, st, pickup, origin=origin, radius=radius, steps=steps,
                       aim=site, reach=0.0 if exact else 1.0, evidence=evidence, blocked_step=blocked_step,
                       allowed_treads=allowed_treads)
    if high and path is not None:
        card_hit("C-753", "壁面高矿从已确认连通的同层干燥邻格拾取")
    return path


def _held_pick(inv: Mapping[str, Any], st: Mapping[str, Any], equipped: str) -> str:
    if "held" not in inv and "held" not in st:
        return equipped
    held = inv.get("held", st.get("held"))
    if not isinstance(held, Mapping):
        return ""
    dur = held.get("durability")
    if isinstance(dur, (tuple, list)) and dur and type(dur[0]) is int and dur[0] <= 0:
        return ""
    return _name(held)


def mine_reachable_ores_and_record(
    ex: "Executor", state: "State", *, blocks: Iterable[Mapping[str, Any]] | None = None,
    scan_radius: int = 8, max_mine: int = 4, dimension: str | None = None,
    excluded: Collection[Sequence[int]] = (), target_ores: Collection[str] = (),
    skip_target_ores: bool = True, allow_scan: bool = False, allow_step: bool = False,
    step_radius: float = 6.0, vein_cap: int = 12, candidates: Iterable[tuple[str, Cell]] = (),
    eligible_ores: Collection[str] | None = None, allowed_picks: Collection[str] | None = None,
    before_dig: BeforeOreDig | None = None, after_mine: Callable[[], Iterator[dict]] | None = None,
    collect_in_place: bool = True,
    excluded_bonus_ores: Collection[str] = (),
    dig_guard: Callable[[Cell, str], bool] | None = None, dig_reason: str = "opportunistic_ore",
    collect_on_dig: str | None = None,
    pickup_origin: Cell | None = None, pick_order: Callable[[str], Iterable[str]] | None = None,
    previous_tread: Cell | None = None,
    skip_ore: Callable[[Cell], bool] | None = None,
    in_place_hostile_safe: Callable[[Mapping[str, Any]], bool] | None = None,
    allowed_treads: Collection[Cell] | None = None,
) -> Generator[dict, None, int]:
    """Return confirmed breaks, recording sightings even when mining is disallowed.

    Short steps approach and collect on proven dry ground, discover exposed veins,
    then retrace to the same entry stance unless a dig ends on a verified mine
    landing without a level return edge. Step-mode ``max_mine`` and ``vein_cap``
    limit dig attempts, including failed digs. ``candidates`` supplies memo
    locations, not new sightings. ``collect_in_place=False`` disables pickup.
    In-place digs stop rather than continue mining after a verified local drift.
    ``excluded_bonus_ores`` filters mining only, not sightings.
    ``pickup_origin`` anchors digs to a confirmed dry landing but permits a short
    pickup and immediate return. If a dig drifts to a freshly verified landing
    on a recorded Overworld mine route or the caller's just-traversed
    ``previous_tread``, stop there and keep the confirmed breaks.
    Skip an anchored side ore if its drop cannot fit after safe local decluttering.
    ``pick_order`` ranks and restricts the tools passed to /dig by ore name,
    independently of the current hand.

    ``before_dig(cell)`` can prepare a pick or veto further digs; ``after_mine()``
    runs after each confirmed break and permitted local pickup. Hooks must
    restore their entry stance. Both may yield Executor actions.
    ``dig_guard`` rechecks excavation after equipping. ``collect_on_dig`` requires
    a near pickup stance and confirms collection of that item in inventory.
    Each pickup cut checks space for the selected ore, including during a vein sweep.
    ``in_place_hostile_safe`` supplies the enclosure-specific proximity guard;
    approaches, detours and anchored pickup keep the ordinary eight-block guard.
    ``allowed_treads`` limits planned approach and pickup steps to the recorded enclosure.
    """
    anchored = pickup_origin is not None
    allow_step = allow_step and not anchored
    grounded = allow_step or anchored
    hostile_guard = None if grounded else in_place_hostile_safe
    if (not allow_step and not candidates and eligible_ores is None and allowed_picks is None
            and not anchored and pick_order is None and skip_ore is None
            and before_dig is None and after_mine is None and dig_guard is None and hostile_guard is None
            and dig_reason == "opportunistic_ore" and collect_in_place and collect_on_dig is None):
        return (yield from _mine_reachable_in_place(
            ex, state, blocks=blocks, scan_radius=scan_radius, max_mine=max_mine, dimension=dimension,
            excluded=excluded, target_ores=target_ores, skip_target_ores=skip_target_ores, allow_scan=allow_scan,
            excluded_bonus_ores=excluded_bonus_ores,
        ))

    snapshot = _state_snap(state)
    if snapshot.get("alive") is False:
        return 0
    dim = ledger_dimension(state, dimension)
    cache = voxel_cache_for(state)
    if blocks is None and allow_scan:
        ore_types = sorted(eligible_ores) if anchored and eligible_ores is not None else ores_for_dimension(dim)
        find = getattr(ex.client, "find_blocks", None)
        if ore_types and callable(find):
            try:
                types = [*ore_types, *STRONGHOLD_SCAN_BLOCKS] if anchored and dim == "overworld" else list(ore_types)
                found = find(types=types, radius=max(1, int(scan_radius)), limit=24)
            except ApiError as exc:
                if _interrupted(exc, exc.code, exc.extra):
                    raise
            else:
                if isinstance(found, Mapping):
                    blocks = found.get("blocks")
                    cache.ingest_find_blocks(found, dimension=dim, client=ex.client)

    ores = {cell: name for raw, pos in candidates
            if (name := bare(raw).strip().lower()) in _BLOCK_TO_ORE_CAT and (cell := _cell(pos)) is not None}
    if blocks is not None:
        rows = blocks if isinstance(blocks, Sequence) else tuple(blocks)
        if anchored and dim == "overworld":
            record_stronghold(memo_for(state), (
                (row.get("name"), row.get("pos"), row.get("properties"))
                for row in rows if isinstance(row, Mapping)
            ), dimension=dim)
        record_ore_observations(state, rows, dimension=dim, origin=snapshot)
        for row in rows:
            if isinstance(row, Mapping) and (name := _name(row)) in _BLOCK_TO_ORE_CAT:
                if (cell := _cell(row.get("pos"))) is not None:
                    ores[cell] = name
    cap = min(vein_cap, 12)
    if not ores or max_mine <= 0 or (allow_step and cap <= 0):
        return 0

    epoch = ex._preempt_epoch
    st = state.refresh_status(ex.client, max_age_s=0)

    def safe_ore_stance(status):
        return (_safe_status(status, dim, grounded=grounded, hostile_clearance=8.0 if hostile_guard is None else None)
                and (hostile_guard is None or hostile_guard(status)))

    if not safe_ore_stance(st) or _preempted(ex, state, epoch):
        return 0
    origin = feet_pos(st)
    origin_cell = block_cell(origin)
    if anchored and origin_cell != pickup_origin:
        raise Replan("顺手采矿前已离开确认落脚的矿道格")
    scope = state.world_scope()
    trail = [origin]
    protected = {cell for pos in excluded if (cell := _cell(pos)) is not None}
    protected.update(_floor(origin))
    from .mine_return import is_in_known_mine, recorded_mine_waypoints

    for path in recorded_mine_waypoints(state):
        for pos in path:
            protected.update(_floor(feet_pos(pos)))
    if allow_step and _dry_edge(ex, origin, origin, {}) is None:
        return 0

    collect = collect_in_place and (not grounded or collect_on_dig is not None)
    reach = DIG_EYE_REACH
    if not collect or grounded:
        from .batch_dig import FAST_DIG_REACH

        # §4.2: stay comfortably inside the API's auto-approach threshold.
        reach = FAST_DIG_REACH
    radius = max(0.0, min(step_radius, 20.0)) if allow_step else reach
    pickup_radius = min(radius, 3.0) if anchored else radius
    remaining = int(radius) if allow_step else 0
    skip = {bare(n).strip().lower() for n in target_ores} if skip_target_ores else set()
    skip.update(bare(name).strip().lower() for name in excluded_bonus_ores)
    eligible = None if eligible_ores is None else {bare(n).strip().lower() for n in eligible_ores}
    picks = None if allowed_picks is None else {bare(n).strip().lower() for n in allowed_picks}
    pending = set(ores)
    checked: set[Cell] = set()
    attempted: set[Cell] = set()
    memo = memo_for(state)
    if collect_in_place:
        state.invalidate_inventory()
    inv = state.refresh_inventory(ex.client)
    equipped = ""
    mined = 0

    def recover_landing(
        anchor: Point3, target: Cell, *, message: str = "顺手采矿期间离开已确认的矿道站位",
    ) -> Generator[dict, None, None]:
        nonlocal st, inv
        if not (yield from retreat_ore_drift(ex, state, st, anchor, target, dim=dim, scope=scope, epoch=epoch)):
            raise Replan(message)
        st, inv = state.st, state.refresh_inventory(ex.client)
        card_hit("C-1206", "顺采落脚未确认，退回已核验矿道并冷却目标矿点")

    def refresh(
        expected: Point3 | None = None, *, after_dig: Cell | None = None,
    ) -> Generator[dict, None, bool]:
        nonlocal st, inv
        before = st
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or _preempted(ex, state, epoch) or _hurt(before, st)
                or st.get("alive") is False or _status_dimension(st, dim) != dim):
            raise Replan("interrupted: 顺手采矿期间受伤、死亡、切换维度或被抢占")
        safe = safe_ore_stance(st)
        displaced = expected is not None and not _at(st, expected)
        if displaced:
            if after_dig is None:
                raise Replan("顺手采矿期间离开已确认的矿道站位")
            message = "顺手采矿期间离开已确认的矿道站位"
            if safe:
                try:
                    if len(trail) > 1:
                        dry = _recover_step_drift(ex, st, dim, expected, trail)
                    else:
                        # Digs from entry may also slip off the original stance.
                        _check_local_ore_drift(ex, st, dim, expected)
                        current = feet_pos(st)
                        if anchored and (landing := block_cell(current)) != block_cell(expected):
                            if dim != "overworld":
                                raise Replan(message)
                            if is_in_known_mine(state, current, recorded_only=True):
                                card_hit("C-875", "锚定顺采挖后偏移至已记录的干燥矿道，原地收手并保留已采数量")
                            elif landing == previous_tread:
                                card_hit("C-1213", "顺采退回本趟尚未存档的上一干阶，交回阶梯下探")
                            else:
                                raise Replan(message)
                            trail[:] = [current]
                        dry = True
                    if dry:
                        inv = state.refresh_inventory(ex.client)
                        return False
                except _OreLandingMiss as err:
                    if not grounded:
                        raise
                    message = str(err)
            if not grounded:
                raise Replan(message)
            yield from recover_landing(trail[-1], after_dig, message=message)
            return False
        if not safe and (after_dig is not None or len(trail) > 1):
            raise Replan("interrupted: 顺手采矿后矿道站位不再安全")
        if safe:
            inv = state.refresh_inventory(ex.client)
        return safe

    def follow(path: Sequence[Point3], reason: str, *, target: Cell) -> Generator[dict, None, bool]:
        nonlocal remaining
        for pos in path:
            remaining -= 1
            try:
                floor = yield from _walk_edge(
                    ex, state, trail[-1], pos, dim=dim, scope=scope, epoch=epoch, reason=reason,
                    forbidden_floor=target if reason == "ore_sweep_step" else None,
                )
            except _OreLandingMiss:
                if not (yield from retreat_ore_drift(
                    ex, state, state.st, trail[-1], target, dim=dim, scope=scope, epoch=epoch,
                )):
                    raise
                card_hit("C-1206", "顺采短步未确认落脚，退回上一矿道格并冷却目标矿点")
                return False
            if floor is None:
                return False
            protected.update(floor)
            if pos in trail:
                del trail[trail.index(pos) + 1:]
            else:
                trail.append(pos)
            if collect_in_place:
                state.invalidate_inventory()  # A dry step can pick up loose drops before the next ore.
            if not (yield from refresh(pos)):
                return False
        return True

    def collect_observed(cell: Cell, src: Cell, drops: Collection[str], blocked_step: Cell | None):
        if remaining <= 0 or not callable(getattr(ex.client, "get_entities", None)):
            return
        from .field import _drop_name, collect_drops, scan_entities

        foot = src[0], src[1] - 1, src[2]
        blocks = mining_blocks(ex, (foot, cell), dimension=dim, force=True, snapshot={})
        support = blocks.get(foot, {})
        if _name(support) not in _DRY_SUPPORT or not _dry(support) or not _open(blocks.get(cell, {})):
            return
        scan = scan_entities(ex, state, "item", radius=5)
        for entity in scan["entities"]:
            item = _drop_name(entity)
            landed = _cell(entity["pos"])
            if (item not in drops or landed is None
                    or math.dist(block_center(cell), entity["pos"]) > 4):
                continue
            path = _pickup_route(ex, st, landed, origin=origin, radius=pickup_radius, steps=remaining,
                                 evidence={}, blocked_step=blocked_step, allowed_treads=allowed_treads)
            if not path:
                continue

            def walk_to_drop(_pos):
                yield from follow(path, "ore_sweep_collect_drop", target=cell)

            card_hit("C-753", "拾取点缺失或未收到矿产，沿核验干路补捡观测到的矿物")
            yield from collect_drops(ex, state, item, max_targets=1, observed=(entity,),
                                     walk_to_drop=walk_to_drop)
            return

    def remember(cell: Cell, name: str) -> None:
        memo.record_seen(_BLOCK_TO_ORE_CAT[name], name, cell, dimension=dim, dist=eye_to_block_dist(st, cell))

    def inspect(cell: Cell, name: str) -> tuple[dict, bool]:
        pos = feet_pos(st)
        geometry = _edge_geometry(pos, pos) if grounded else None
        cells = chain(_reach_cells(st, cell, reach), chain.from_iterable(geometry or ()))
        faces, evidence, snapshot = _ore_evidence(ex, cell, dim, cells)
        block = evidence.get(cell, {})
        actual = _name(block)
        if actual != name:
            if actual and actual != "void_air":
                if ore_category(actual) != _BLOCK_TO_ORE_CAT[name]:
                    memo.mark_depleted(cell, dimension=dim, category=_BLOCK_TO_ORE_CAT[name])
                if actual in _BLOCK_TO_ORE_CAT and any(_open(evidence.get(c, {})) for c in faces):
                    remember(cell, actual)
                pending.discard(cell)
            return {}, False
        x, y, z = cell
        above = _name(evidence.get((x, y + 1, z), {}))
        if (block.get("diggable") is False or above in _FALLING or above.endswith("_concrete_powder")
                or (grounded and y == origin_cell[1] - 1 and above in _OPEN_AIR)
                or not _dry(block) or not all(_dry(evidence.get(c, {})) for c in faces)
                or not any(_open(evidence.get(c, {})) for c in faces)):
            return {}, False
        safe_reach = (cell not in protected
                      and (not grounded or (geometry is not None and _check_dry_edge(
                          ex, geometry, evidence, force=False, snapshot=snapshot,
                      ) is not None))
                      and (collect_on_dig is None or _near_ore_pickup(block_cell(pos), cell))
                      and _mining_reach(ex, st, cell, reach, evidence, snapshot=snapshot)
                      and (skip_ore is None or not skip_ore(cell)))
        return block, safe_reach

    def choose_pick(name: str, preferred: str = "") -> str | None:
        legal = required_picks_for_ore(name)
        if pick_order is not None:
            return next((p for p in pick_order(name) if p in legal and (picks is None or p in picks)
                         and _has_usable_pick(state, p)), None)
        if preferred in legal and (picks is None or preferred in picks) and _has_usable_pick(state, preferred):
            return preferred
        return next((p for p in legal if (picks is None or p in picks) and _has_usable_pick(state, p)), None)

    pickup_blocked = None
    while (len(attempted) if grounded or not collect else mined) < max_mine:
        ranked = None
        for cell in pending:
            name = ores[cell]
            if (cell in attempted or cell in checked or cell in protected or name in skip
                    or (eligible is not None and name not in eligible) or under_feet(origin, cell)
                    or ore_drift_cooling(state, cell, dim)
                    or memo.is_blocked(cell, dimension=dim, category=_BLOCK_TO_ORE_CAT[name])):
                continue
            dist = eye_to_block_dist(origin if allow_step else st, cell, sneaking=st.get("sneaking") is True)
            if dist <= radius and choose_pick(name) is not None:
                key = (_ORE_PRIORITY.get(name, 9), dist, cell)
                if ranked is None or key < ranked:
                    ranked = key
        if ranked is None:
            break
        _, _, cell = ranked
        checked.add(cell)
        name = ores[cell]
        if allow_step and _vein_at_cap(cell, ores, attempted, cap):
            continue
        if not (yield from refresh(trail[-1] if grounded or not collect else None)):
            break
        block, in_reach = inspect(cell, name)
        if not block:
            continue
        if not in_reach:
            if not allow_step or remaining <= 0:
                continue

            def dig_stance(status: dict, blocks: dict[Cell, dict]) -> bool:
                return ((collect_on_dig is None or _near_ore_pickup(block_cell(status["pos"]), cell))
                        and _mining_reach(ex, status, cell, reach, blocks))

            path = _plan_route(
                ex, st, dig_stance, origin=origin, radius=radius, steps=remaining, aim=cell,
                reach=1.0 if collect_on_dig is not None else reach, forbidden_floor=cell, allowed_treads=allowed_treads,
            )
            if not path:
                continue
            if not (yield from follow(path, "ore_sweep_step", target=cell)):
                break
            block, in_reach = inspect(cell, name)
            if not in_reach:
                continue
        src = block_cell(st["pos"])
        if cache.is_unreachable("ore_ledger", cell, dimension=dim, stance_cell=src):
            continue
        stance = feet_pos(st)
        if before_dig is not None:
            if _preempted(ex, state, epoch):
                raise Replan("interrupted: 顺手采矿准备前被抢占")
            proceed = yield from before_dig(cell)
            state.invalidate_inventory()
            if not (yield from refresh(stance)) or proceed is False:
                break
            block, in_reach = inspect(cell, name)
            if not in_reach:
                continue
        held = _held_pick(inv, st, equipped)
        pick = choose_pick(name, held if before_dig is not None else "")
        if pick is None:
            continue
        if pick_order is None and held != pick:
            if _preempted(ex, state, epoch):
                raise Replan("interrupted: 顺手采矿装备前被抢占")
            try:
                receipt = ex.equip(pick, slot="hand", stop_on=_STOP_ON)
            except (Replan, ApiError) as exc:
                code, extra = failure(exc)
                yield rec("equip", item=pick, slot="hand", reason="opportunistic_ore", error_code=code)
                if _interrupted(exc, code, extra):
                    raise
                if not (yield from refresh(stance)):
                    break
                continue
            yield rec("equip", receipt, item=pick, slot="hand", reason="opportunistic_ore")
            _check_receipt(receipt)
            hand = receipt.get("held")
            equipped = _name(hand) if isinstance(hand, Mapping) else bare(receipt.get("equipped"))
            if not (yield from refresh(stance)):
                break
            block, in_reach = inspect(cell, name)
            if not in_reach:
                continue
        if pick_order is None and (_held_pick(inv, st, equipped) != pick or not _has_usable_pick(state, pick)
                                   or block.get("harvest_tool_ok") is False):
            continue
        product = _ORE_PRODUCTS.get(name.removeprefix("deepslate_"))
        full_side_bag = anchored and collect_in_place and empty_slot_count(state) == 0
        if collect_in_place:
            try:
                ready_stance = yield from ensure_ore_pickup_space(
                    ex, state, collect_on_dig or product or name, st, epoch=epoch, scope=scope,
                )
            except OrePickupFull as err:
                if anchored:
                    continue  # The next ore may have a mergeable stack.
                pickup_blocked = err
                break  # Retrace the already-verified detour before handing inventory pressure to the caller.
            if ready_stance is not st:
                st, inv = ready_stance, state.inventory
                if not safe_ore_stance(st):
                    break
                block, in_reach = inspect(cell, name)
                if not in_reach:
                    continue
                if pick_order is None:
                    if (block.get("harvest_tool_ok") is False or _held_pick(inv, st, equipped) != pick
                            or not _has_usable_pick(state, pick)):
                        continue
                elif (pick := choose_pick(name)) is None:
                    continue
        if dig_guard is not None and not dig_guard(cell, name):
            continue
        if _preempted(ex, state, epoch):
            raise Replan("interrupted: 顺手采矿开凿前被抢占")

        attempted.add(cell)
        cat = _BLOCK_TO_ORE_CAT[name]
        drops: Collection[str] = ()
        if collect_on_dig is not None:
            drops = (collect_on_dig,)
        elif grounded and collect_in_place:
            drops = (product, name) if product and product != name else (name,) if product else _ANY_ORE_DROPS
        drop_before = sum(state.count(item) for item in drops)
        pos = list(cell)
        try:
            with track_local_mutation(ex, state, cell, dimension=dim):
                options = {"tool": pick} if pick_order is not None else {}
                if full_side_bag:
                    card_hit("C-1070", f"满包时确认可拾取 {product or name}，放行落脚点顺采")
                dug = ex.dig(pos, collect=collect, stop_on=_STOP_ON, retries=0, **options)
        except (Replan, ApiError) as exc:
            code, extra = failure(exc)
            yield rec("dig", pos=pos, collect=collect, item=name, reason=dig_reason, error_code=code)
            if _interrupted(exc, code, extra):
                raise
            if code == "protected_region":
                memo.mark_protected(cell, dimension=dim, category=cat, block=name)
            elif code not in _RECOVERABLE_DIG_CODES and grounded and (
                not anchored or code not in ("missing_item", "inventory_full", "nothing_to_dig")
            ):
                raise
            stable = yield from refresh(stance, after_dig=cell)
            if code in _RECOVERABLE_DIG_CODES and not ore_drift_cooling(state, cell, dim):
                cache.mark_unreachable("ore_ledger", cell, dimension=dim, stance_cell=src)
            if not stable:
                break
            continue
        yield rec("dig", dug, pos=pos, collect=collect, item=name, reason=dig_reason)
        _check_receipt(dug)
        confirmed = bare(dug.get("dug")) == name
        # Start a new probe after the edit; dig invalidation covers cells we have not read yet.
        post_edit: dict[Cell, dict] = {}
        if not confirmed and dig_guard is None and dug.get("recovered") is True:
            post_edit = mining_blocks(ex, (cell,), dimension=dim, force=True, snapshot={})
            confirmed = _open(post_edit.get(cell, {}))
        if confirmed:
            memo.mark_depleted(cell, dimension=dim, category=cat)
            mined += 1
            if allow_step:
                card_hit("C-237", "ore_sweep_mine")
            if anchored and not dug.get("warning") and bare(dug.get("tool")) == pick:
                card_hit("C-593", f"确认矿道落脚后原地顺采 {name}，指定 {pick}")
        if not (yield from refresh(None if collect_on_dig is not None else stance, after_dig=cell)):
            break
        if grounded:
            current = feet_pos(st)
            if _dry_edge(ex, current, current, post_edit, force=not confirmed) is None:
                yield from recover_landing(trail[-1], cell)
                break
            if collect_on_dig is not None and not _at(st, stance):
                floor = yield from _walk_edge(
                    ex, state, current, stance, dim=dim, scope=scope, epoch=epoch, reason="ore_sweep_return",
                )
                if floor is None or not (yield from refresh(stance)):
                    raise Replan("采集矿石后未能返回已确认的矿道站位")
                protected.update(floor)
            if allow_step and confirmed:
                card_hit("C-532", "开凿后复用本次落脚、暴露矿面与拾取探测证据")
                for other, other_name in _exposed_neighbors(ex, cell, post_edit):
                    if other not in attempted:
                        remember(other, other_name)
                        ores[other] = other_name
                        if ore_category(other_name) == cat and other_name not in skip:
                            pending.add(other)
                checked.clear()
        tool = bare(dug.get("tool"))
        if dug.get("warning") or (tool and tool != pick):
            break
        if not confirmed:
            if dig_guard is not None:
                break
            continue

        pickup_missed = False
        gained = dug.get("gained") or {}
        gained_ore = any(gained.get(item, 0) > 0 for item in drops)
        if (drops and (collect_on_dig is not None or not gained_ore)
                and sum(state.count(item) for item in drops) <= drop_before):
            if gained and not gained_ore:
                card_hit("C-753", "挖掘回执含杂物但没有目标矿产，仍检查掉落")
            if anchored:
                remaining = int(pickup_radius)
            path = _pickup_route(ex, st, cell, origin=origin, radius=pickup_radius, steps=remaining,
                                 evidence=post_edit, allowed_treads=allowed_treads)
            blocked_step = None
            if path:
                budget = remaining
                pickup_missed = not (yield from follow(path, "ore_sweep_pickup", target=cell))
                if pickup_missed and ore_drift_cooling(state, cell, dim):
                    break
                if pickup_missed:
                    blocked_step = block_cell(path[budget - remaining - 1])
            if sum(state.count(item) for item in drops) <= drop_before:
                if path is not None and not pickup_missed:
                    # A drop can still be in its vanilla pickup delay when we reach the stance.
                    time.sleep(0.5)
                    state.invalidate_inventory()
                    if not (yield from refresh(trail[-1])):
                        break
                if sum(state.count(item) for item in drops) <= drop_before:
                    yield from collect_observed(cell, src, drops, blocked_step)
                    pickup_missed = pickup_missed and sum(state.count(item) for item in drops) <= drop_before
            if anchored and len(trail) > 1:
                yield from _retrace(ex, state, trail, dim=dim, scope=scope, epoch=epoch)
                if not (yield from refresh(origin)):
                    break
                if sum(state.count(item) for item in drops) > drop_before:
                    card_hit("C-593", "顺采掉落沿已核验干路短步拾取并原路返回")
        if collect_on_dig is not None:
            if state.count(collect_on_dig) <= drop_before:
                yield rec("ore_route_skip", pos=pos, error_code="drop_uncollected", reason=dig_reason)
                break
            if dig_reason == "short_ore_vein":
                card_hit("C-298", "确认短隧揭开的铁矿已拾取入包")
        if after_mine is not None:
            stance = feet_pos(st)
            if _preempted(ex, state, epoch):
                raise Replan("interrupted: 顺手采矿收尾前被抢占")
            yield from after_mine()
            state.invalidate_inventory()
            if not (yield from refresh(stance)):
                break
        if pickup_missed:
            break

    if len(trail) > 1:
        yield from _retrace(ex, state, trail, dim=dim, scope=scope, epoch=epoch)
        state.refresh_inventory(ex.client)
    if pickup_blocked is not None:
        raise pickup_blocked
    return mined
