"""营地基础存储、三区分级仓库、自动穿甲补给与受控捡尸技能（Sprint 1.3 + Sprint 1.5）。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from time import monotonic
from typing import TYPE_CHECKING, Any, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from . import nav_control
from .base import REQUIRED, Param, Skill, failure, rec
from .camp_access import (
    CHEST_ACCESS_BACKOFF_S, CONTAINERS as _CONTAINER_BLOCKS, ChestGeometry, _deposit_origin, camp_chests,
    chest_approach_cells, chest_in_opening_reach, clear_deposit_approach, defer_deposit_approach, deposit_at_surface,
    deposit_local_chests, deposit_short_approach_worthwhile, home_storage_room, local_restart_table, observe_chest_geometry,
    observed_deposit_access, recheck_deposit_stand, restart_deposit_site, stash_trip_chests, stash_surface_stand,
    storage_wait_active, note_storage_wait, STASH_TRIP_RADIUS,
    _DEPOSIT_RADIUS,
    record_withdraw_backoff, withdraw_on_backoff, withdraw_route_allowed, withdraw_safe, withdraw_targets,
)
from .camp_field import (
    FIELD_STASH_MODE, _FIELD_STASH_RETRY_S, _can_open_craft_slot, field_plank_goal,
    field_stash_blocker, field_stash_site_available, field_stash_unavailable,
    field_work_blocker, inventory_pressure, open_craft_slot, place_field_fixture, pressure_chests, require_field_work,
)
from .camp_plan import (
    ARMOR_BY_SLOT as _ARMOR_BY_SLOT, ARMOR_SLOTS, COOKED_FOOD_ORDER, EDIBLE_FOODS as _EDIBLE_FOODS,
    CAMP_CHEST_ACCESS, INTERACT_EYE_REACH, PLANK_ITEMS as _PLANK_ITEMS, STONE_OR_BETTER_SWORDS, SWORD_ORDER,
    GEAR_SUFFIX, HIGH_VALUE_ITEMS,
    adjacent_to_any_chest as _adjacent_to_any_chest, aggregate_container as _aggregate_container,
    clear_deposit_failure, deposit_chest_fused, record_deposit_failure,
    armor_equip_slot_for, classify_chest_role, compute_deposit_plan, compute_withdraw_plan, deposit_limits,
    compute_field_deposit_plan,
    deposit_material_plan,
    empty_slot_count, restart_kit_for, restart_withdraw_plan,
    has_chest_or_materials as _has_chest_or_materials, has_surplus_for_deposit,
    is_near_camp, is_protected_cell as _is_protected_cell, needs_camp_withdraw,
    record_protected_cell as _record_protected_cell, state_dim as _state_dim, state_snap as _state_snap,
    sync_camp_memo as _sync_camp_memo,
)
from .chest_observation import chest_location as _chest_location, record_opened_chest as _record_opened_chest
from .chest_observation import save_chest_view as _save_chest_view
from .corpse_recovery import plan_corpse_recovery, recover_corpse
from .declutter import SHAFT_SEAL_CARRY
from .field import (
    _grounded, _observed_block, _support_cells, is_placement_space, place_block, scan_blocks,
    settle_local_status,
)
from .items import AIR, NAV_FAIL_CODES, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare, is_safe_solid_floor
from .mine_return import is_in_known_mine, is_underground_in_mine
from .nav import overlaps_player_aabb
from .observations import refresh_inventory
from .reach_check import allow_near_dry_segment_retry, move_or_fallback
from .recipes import _table_position, craft_bag_counts, craft_once, craft_recipe
from .registry import register
from .sightline import Cell, Point3, block_cell, can_reach_block, eye_to_block_dist, feet_pos, point3
from .windows import is_storage_window, put_window_item, take_container_item, window_amount, window_view
from .world_memo import ALL_LOG_BLOCKS, _CAMP_OVERFLOW_PREFIX, is_tree_support, memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State
    from .home_room import HomeRoom

_ADJACENT = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
_RING_SHIFTS = ((8, 0), (-8, 0), (0, 8), (0, -8), (8, 8), (-8, 8), (8, -8), (-8, -8))
_LOG_PLANK_PAIRS = tuple((log, log.removesuffix("_log") + "_planks") for log in ALL_LOG_BLOCKS)
_FULL_RECHECK_S = 180.0
NETHER_BACKUP_MODE = "deposit_nether_backup"
_NETHER_CAMP_DIST = 32
_PORTAL_OBSIDIAN = 10


def _deposit_plan(state: State, mode: str) -> list[tuple[str, int]]:
    plan = compute_deposit_plan(state)
    if mode != NETHER_BACKUP_MODE:
        return plan
    # Regular carry quotas keep one shield, the best armor in each slot, food and blast blocks.
    # Also keep the frame stock and any gold armor for the piglins.
    obsidian_excess = max(0, state.count("obsidian") - _PORTAL_OBSIDIAN)
    return [(item, qty if item != "obsidian" else min(qty, obsidian_excess))
            for item, qty in plan
            if (item != "obsidian" or obsidian_excess)
            and not (item.startswith("golden_") and armor_equip_slot_for(item))]


def _carried_valuables(state: State) -> dict[str, int]:
    counts: dict[str, int] = {}
    for stack in state.inventory.get("items") or ():
        name = bare(stack.get("name"))
        if name in HIGH_VALUE_ITEMS or name.endswith(GEAR_SUFFIX):
            counts[name] = counts.get(name, 0) + int(stack["count"])
    return counts


@dataclass(slots=True)
class _DepositCapacity:
    full_until: dict[Cell, float] = field(default_factory=dict)
    retry_at: float = 0.0
    known_chests: set[Cell] = field(default_factory=set)
    valuables: dict[str, int] = field(default_factory=dict)
    restart_full: tuple[Cell, float] | None = None

    def waiting(self, state: State, chests: set[Cell]) -> bool:
        return (monotonic() < self.retry_at and chests <= self.known_chests
                and not any(qty > self.valuables.get(item, 0) for item, qty in _carried_valuables(state).items()))

    def mark_full(self, cell: Cell) -> None:
        self.full_until[cell] = monotonic() + _FULL_RECHECK_S


_DEPOSIT_CAPACITY: WeakKeyDictionary[State, dict[str, _DepositCapacity]] = WeakKeyDictionary()


def _full_cells(capacity: _DepositCapacity | None) -> set[Cell]:
    now = monotonic()
    return {cell for cell, until in capacity.full_until.items() if until > now} if capacity else set()


def _pressure_deposit_candidates(state: State, status: Mapping, chests: dict[str, Cell]):
    if not inventory_pressure(state) or not compute_field_deposit_plan(state):
        return []
    capacity = _DEPOSIT_CAPACITY.get(state, {}).get(state.world_scope()[0])
    full = _full_cells(capacity)
    if any(cell not in full and not deposit_chest_fused(state, cell)
           for cell in observed_deposit_access(state, status) if cell in chests.values()):
        return []  # Keep the established camp deposit/short approach when available.
    return pressure_chests(state, status, full=full)


def _no_camp_place_spot() -> EnvBlocked:
    return EnvBlocked("周围未找到可安全放置营地设施的实心支撑空位", missing_predicate="camp_place_spot", searched_volume="角色周围 1 格实心支撑平面", wake_on="chunk_moved")


def _require_camp_chest_stance(ex: "Executor", state: "State", status: dict) -> dict:
    unsettled = status.get("on_ground") is False
    if unsettled:
        status = settle_local_status(ex, state)
        unsettled = status.get("on_ground") is not True

    cells = tuple(_support_cells(feet_pos(status)))
    # While airborne, nearby ground distinguishes a landing delay from a canopy.
    # A tree block in the first supporting layer cannot be cleared by ground below it.
    for depth in range(3 if unsettled else 1):
        solid = False
        for x, y, z in cells:
            floor = _observed_block(ex, (x, y - depth, z))
            if is_tree_support(bare(floor.get("name"))):
                break
            solid |= is_safe_solid_floor(floor)
        else:
            if not solid:
                continue
            if unsettled:
                card_hit("C-395", "脚下有非树冠实心支撑，落地未稳仅重规划")
                raise Replan("建营地箱前站位尚未稳定落地")
            return status
        break

    card_hit("C-395", "脚下为树冠或未确认近地实心支撑，挂起建箱")
    raise EnvBlocked(
        "身处树冠悬空层，暂缓立营地箱待落回地面后再建",
        missing_predicate="camp_place_spot", searched_volume="脚底碰撞箱覆盖的近地支撑格", wake_on="chunk_moved",
    )


def _find_place_spot(
    ex: "Executor", status: Mapping[str, Any], *, for_chest: bool, require_top_air: bool = True,
    avoid_chests: Sequence[Cell] = (), exclude: Cell | None = None,
) -> tuple[int, int, int]:
    player = feet_pos(status)
    px, py, pz = block_cell(player)
    for dy in (0, 1, -1):
        for dx, dz in _ADJACENT:
            cand = (px + dx, py + dy, pz + dz)
            if cand == exclude or _is_protected_cell(cand):
                continue
            if avoid_chests and _adjacent_to_any_chest(cand, avoid_chests):
                continue
            if not is_placement_space(_observed_block(ex, cand)):
                continue
            floor = _observed_block(ex, (cand[0], cand[1] - 1, cand[2]))
            if (is_safe_solid_floor(floor)
                    and (not require_top_air or bare(_observed_block(ex, (cand[0], cand[1] + 1, cand[2])).get("name")) in AIR)
                    and can_reach_block(ex, status, cand, reach=INTERACT_EYE_REACH)):
                if overlaps_player_aabb(player, cand):
                    card_hit("C-208", "营地选点跳过与玩家碰撞箱相交的合规候选")
                    continue
                if for_chest and is_tree_support(bare(floor.get("name"))):
                    card_hit("C-395", "跳过由自然原木或树叶承托的箱位")
                    continue
                return cand
    raise _no_camp_place_spot()


def _place_with_protection_retry(
    ex: "Executor", state: "State", item: str, dim: str, *, require_top_air: bool = True, avoid_chests: Sequence[tuple[int, int, int]] = (),
    local_only: bool = False,
):
    memo = memo_for(state)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    for_chest = item == "chest"
    for ring_idx in range(1 if local_only else 4):
        last_ring = local_only or ring_idx == 3
        exclude = None
        ring_origin = None
        for _ in range(2):
            status = state.refresh_status(ex.client, max_age_s=0)
            if for_chest:
                status = _require_camp_chest_stance(ex, state, status)
            try:
                spot = _find_place_spot(
                    ex, status, for_chest=for_chest, require_top_air=require_top_air,
                    avoid_chests=avoid_chests, exclude=exclude,
                )
            except EnvBlocked:
                if last_ring:
                    raise
                break
            if exclude is not None:
                card_hit("C-208", "放置因自身碰撞被拒后按新鲜站位补试另一格")
            try:
                def placed(cell, _block):
                    memo.record_chest(cell, dimension=dim, role="camp", items={}, placed=True,
                                      **_chest_location(ex, state))

                yield from place_block(ex, state, item, spot, on_confirmed=placed if for_chest else None)
                return spot
            except Replan as exc:
                code, _ = failure(exc)
                if code == "blocked_by_self":
                    yield rec("self_overlap_skip", item=item, pos=list(spot))
                    if exclude is None:
                        exclude = spot
                        continue
                    if last_ring:
                        raise _no_camp_place_spot() from exc
                    break
                if code != "protected_region":
                    raise
                _record_protected_cell(spot, memo, dim)
                yield rec("protected_region_skip", item=item, pos=list(spot))
                if local_only and exclude is None:
                    exclude = spot
                    continue
                if last_ring:
                    raise
                ring_origin = spot
                break
        status = state.refresh_status(ex.client, max_age_s=0)
        if ring_origin is None:
            ring_origin = block_cell(status.get("pos"))
        px, py, pz = ring_origin
        dx, dz = _RING_SHIFTS[ring_idx]
        dest = [px + dx + 0.5, float(py), pz + dz + 0.5]
        # A route miss may still leave a new stance. Reobserve it before trying the next ring.
        moved = yield from move_or_fallback(
            ex, state, dest, purpose=ManageCampChest.name, rng=2, timeout=30.0,
            allow_direct_after_segments=allow_near_dry_segment_retry(ex, state, status, dest),
            near_direct_only=True,
            on_near_retry=lambda: card_hit("C-960", "搜索营地设施落点时分段受阻，尝试近距干地直达"),
        )
        if (moved.get("interrupted_by") or moved.get("dimension_changed")
                or state.world_scope() != scope or ex._preempt_epoch != epoch):
            raise Replan("搜索营地设施落点的移动被中断")


def _has_single_wood_planks(state: "State", target_planks: int) -> bool:
    return any(state.count(plank) >= target_planks for plank in _PLANK_ITEMS)


def _craft_planks_until(ex: "Executor", state: "State", target_planks: int, *, check_request=None,
                        allow_slot_clear: bool = True):
    if _has_single_wood_planks(state, target_planks):
        return

    # 有的网关不接受混合木板；在可达标的木种中优先选库存最多的一种。
    candidate, best_stock = None, -1
    for log, plank in _LOG_PLANK_PAIRS:
        stock = state.count(plank)
        if stock > best_stock and stock + 4 * state.count(log) >= target_planks:
            candidate, best_stock = plank, stock
    if candidate is not None:
        target = field_plank_goal(state, candidate, target_planks) if not allow_slot_clear else target_planks
        yield from craft_recipe(ex, state, candidate, goal_qty=target, check_request=check_request,
                                allow_slot_clear=allow_slot_clear)
        return

    # 单种凑不齐时，保留支持混合配方的网关上的合成路径。
    while sum(state.count(p) for p in _PLANK_ITEMS) < target_planks:
        plank = next((plank for log, plank in _LOG_PLANK_PAIRS if state.count(log) >= 1), None)
        if plank is None:
            break
        target = state.count(plank) + 4
        if not allow_slot_clear:
            target = field_plank_goal(state, plank, target)
        yield from craft_recipe(ex, state, plank, goal_qty=target, check_request=check_request,
                                allow_slot_clear=allow_slot_clear)

def _ensure_chest_item(ex: "Executor", state: "State", dim: str, *, local_only: bool = False,
                       field_stash: bool = False, local_route=None):
    refresh_inventory(ex, state)
    if state.count("chest") >= 1:
        return
    if not _has_chest_or_materials(state):
        raise EnvBlocked(
            "制作箱子需要 8 块木板，当前木板与原木不足",
            missing_predicate="camp_chest_materials",
            searched_volume="背包木板与原木",
            wake_on="inventory_changed",
        )
    craft_options = {"check_request": lambda: require_field_work(ex, state), "allow_slot_clear": False} if field_stash else {}
    try:
        table_pos = yield from _table_position(ex, state, local_only=local_only)
    except EnvBlocked as exc:
        state.refresh_inventory(ex.client)
        if state.count("crafting_table") < 1:
            if field_stash:
                status = require_field_work(ex, state)
                if not field_stash_site_available(ex, state, status, "crafting_table", local_route=local_route):
                    card_hit("C-1358", "造台前无法同时保留可开箱位，跳过合成")
                    raise field_stash_unavailable(state, status, "附近无法同时放置工作台和可原地打开的野外箱") from exc
            yield from _craft_planks_until(ex, state, 12, **craft_options)
            if sum(state.count(p) for p in _PLANK_ITEMS) < 12:
                raise EnvBlocked(
                    "附近无工作台，且木板不足 12 份（无法同时制作工作台与箱子）",
                    missing_predicate=exc.missing_predicate,
                    searched_volume=f"{exc.searched_volume}及背包木料",
                    wake_on="cell_or_inventory_changed",
                ) from exc
            yield from craft_recipe(ex, state, "crafting_table", goal_qty=1, **craft_options)
        if field_stash:
            table_pos = yield from place_field_fixture(ex, state, "crafting_table", local_route=local_route)
            if local_route is not None:
                memo_for(state).record_station("crafting_table", table_pos, dimension=dim)
        else:
            table_pos = yield from _place_with_protection_retry(
                ex, state, "crafting_table", dim, require_top_air=False, local_only=local_only,
            )
            memo_for(state).record_station("crafting_table", table_pos, dimension=dim)
    # 制台可能消耗原本够做箱子的木板；按制台、放置后的背包重新选。
    state.refresh_inventory(ex.client)
    yield from _craft_planks_until(ex, state, 8, **craft_options)
    bag_before = craft_bag_counts(state, state.refresh_inventory(ex.client))
    before = state.count("chest")
    if field_stash:
        status = require_field_work(ex, state)
        if not field_stash_site_available(ex, state, status, local_route=local_route):
            card_hit("C-1358", "造箱前复核无可开箱落点，跳过合成")
            raise field_stash_unavailable(state, status)
    try:
        receipt = craft_once(ex, state, "chest", before, bag_before, table_pos=table_pos)
    except Replan as exc:
        if failure(exc)[0] != "missing_ingredients":
            raise
        # 合成失败也会使库存失效；先补读，才能按这次失败后的背包变化唤醒。
        state.refresh_inventory(ex.client)
        raise EnvBlocked(
            f"合成 chest 缺材料：{exc}",
            missing_predicate="camp_chest_materials",
            searched_volume="网关合成材料检查与背包",
            wake_on="inventory_changed",
        ) from exc
    yield rec("craft", receipt, item="chest", count=1)
    refresh_inventory(ex, state)
    if state.count("chest") <= before:
        raise Replan("合成 chest 后背包未确认产出")

def _same_withdraw_context(ex: "Executor", state: "State", scope: tuple[str, int, int], epoch: int) -> bool:
    return state.world_scope() == scope and ex._preempt_epoch == epoch and withdraw_safe(state, _state_snap(state))


def _chest_failure(exc: Replan) -> tuple[str, dict]:
    code, extra = failure(exc)
    if code == "stalled" and str(exc) == "stalled_early":
        return code, extra  # Executor already distinguished its watchdog /stop from safety preemption.
    return ("" if "抢占" in str(exc) or extra.get("cause") in ("hurt", "death", "stop") else code), extra


def _camp_access_blocked(message: str, *, retry_after_s: float = 0.0) -> EnvBlocked:
    return EnvBlocked(
        message, missing_predicate=CAMP_CHEST_ACCESS,
        searched_volume="营地容器、箱盖及周围两格站位",
        wake_on="cooldown" if retry_after_s else "cell_or_inventory_changed", retry_after_s=retry_after_s,
    )


class _DepositDeferred(Replan):
    """Wait for a new local storage opportunity instead of imposing a skill cooldown."""


def _chest_opening_reach(ex: "Executor", status: dict, cell: Cell) -> bool:
    """Strict opening geometry first; then the card's 4.5-block standard opening reach."""
    if chest_in_opening_reach(ex, status, cell):
        return True
    if chest_in_opening_reach(ex, status, cell, relaxed=True):
        card_hit("C-1554", "营地箱 4 格内普通可站格放行为开箱站位")
        return True
    return False


def _reach_chest_for_withdraw(ex: "Executor", state: "State", status: dict, chest_pos: Cell):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    dim, origin = scope[0], point3(status.get("pos"), label="当前坐标")
    if not (withdraw_safe(state, status) and withdraw_route_allowed(state, status, dim, chest_pos, origin)):
        raise Replan("当前站位不宜专程接近营地箱")
    if withdraw_on_backoff(state, dim, chest_pos, origin):
        raise Replan(f"营地容器 {chest_pos} 正在退避")

    def check_context():
        if not _same_withdraw_context(ex, state, scope, epoch):
            raise Replan("接近营地箱被安全状态或世界变更中断")

    def check_geometry():
        geometry = observe_chest_geometry(ex, chest_pos)
        check_context()
        if geometry is not None and not geometry.openable:
            record_withdraw_backoff(state, dim, chest_pos, geometry=geometry)
            if geometry.body not in _CONTAINER_BLOCKS:
                memo_for(state).remove_station("chest", chest_pos, dimension=dim, exact=True)
                card_hit("C-280", "营地旧容器已不存在，不再向旧箱位寻路")
                raise _camp_access_blocked(f"营地旧容器 {chest_pos} 已不存在（{geometry.body}）")
            card_hit("C-280", "确认营地箱盖被实心整块封住，不寻路或拆封")
            raise _camp_access_blocked(f"营地箱 {chest_pos} 上方的 {geometry.lid} 挡住箱盖")
        return geometry

    geometry = check_geometry()
    if _chest_opening_reach(ex, status, chest_pos):
        check_context()
        if geometry is None:
            raise Replan(f"营地容器 {chest_pos} 所在区块尚未确认加载")
        return geometry

    observed_miss = False
    stand_count = 0
    unconfirmed_landing = False
    row = memo_for(state).chest_record(chest_pos, dimension=dim)
    preferred = tuple(row["stand"]) if row and row["stand"] else None
    stands = chest_approach_cells(ex, status, chest_pos, preferred=preferred, relaxed=True)
    for stand_count, stand in enumerate(islice(stands, 4), start=1):
        check_context()
        dest = list(stand)
        if stand_count > 2:
            card_hit("C-1239", "尝试第三或第四个可开箱站位")
        card_hit("C-280", "改走有承重、净空与箱体视线的开箱站位")
        try:
            moved = yield from move_or_fallback(
                ex, state, dest, purpose=ManageCampChest.name, rng=0.4,
                timeout=12.0, allow_edits=False,
                allow_direct_after_segments=allow_near_dry_segment_retry(ex, state, status, dest),
                near_direct_only=True,
                on_near_retry=lambda: card_hit("C-960", "接近营地箱开窗站位时分段受阻，尝试近距干地直达"),
            )
            err = moved.get("error")
            if (moved.get("ok") is False and err is not None
                    and _chest_failure(err)[0] not in (*NAV_FAIL_CODES, "stalled_early", "unreachable_recent")):
                raise err
        except Replan as exc:
            if _chest_failure(exc)[0] == "timeout" and _same_withdraw_context(ex, state, scope, epoch):
                record_withdraw_backoff(state, dim, chest_pos, origin=origin)
            raise
        if moved.get("interrupted_by") or moved.get("dimension_changed"):
            raise Replan("接近营地箱的移动已中断或切维")
        check_context()
        if moved.get("reason") == "unreachable_recent":
            continue
        observed_miss = True
        status = settle_local_status(ex, state)
        check_context()
        if status.get("ready") is False or status.get("alive") is False:
            raise Replan("接近营地箱后角色未就绪")
        if not _grounded(ex, status):
            unconfirmed_landing = True
            card_hit("C-359", "开箱站位未确认落地，继续尝试剩余站位")
            continue
        if _chest_opening_reach(ex, status, chest_pos):
            if (geometry := check_geometry()) is not None:
                return geometry
    check_context()
    record_withdraw_backoff(state, dim, chest_pos, origin=origin)
    if not stand_count:
        record_withdraw_backoff(state, dim, chest_pos, origin=None)
        card_hit("C-1239", "没有生成开箱站位，记录起步区和箱级退避")
    elif not observed_miss:
        card_hit("C-1239", "全部开箱站位已在寻路冷却，仍记录起步区退避")
    card_hit("C-280", "用尽可开箱站位预算，从当前站位挂起营地操作")
    message = f"营地容器 {chest_pos} 没有可达开箱站位"
    if unconfirmed_landing:
        card_hit("C-359", "开箱站位用尽且未确认落地，按环境挂起")
        message += "（未确认安全落地）"
    raise _camp_access_blocked(message)


def _walk_deposit_chest(ex: "Executor", state: "State", chest_pos: Cell):
    """Walk a deliberate ≤32-block stash trip to a verified opening stand."""
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def check_context():
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("营地存仓被安全状态或世界变更中断")

    status = state.refresh_status(ex.client, max_age_s=0)
    row = memo_for(state).chest_record(chest_pos, dimension=scope[0])
    preferred = tuple(row["stand"]) if row and row["stand"] else None
    for stand in islice(chest_approach_cells(ex, status, chest_pos, preferred=preferred, relaxed=True), 4):
        check_context()
        dest = list(stand)
        try:
            moved = yield from move_or_fallback(
                ex, state, dest, purpose=ManageCampChest.name, rng=0.4, timeout=20.0,
                allow_edits=False,
                allow_direct_after_segments=allow_near_dry_segment_retry(ex, state, status, dest),
                near_direct_only=True,
                on_near_retry=lambda: card_hit("C-1516", "专程存仓接近分段受阻，尝试近距干地直达"),
            )
            err = moved.get("error")
            if (moved.get("ok") is False and err is not None
                    and _chest_failure(err)[0] not in (*NAV_FAIL_CODES, "stalled_early", "unreachable_recent")):
                raise err
        except Replan as exc:
            if _chest_failure(exc)[0] in (*NAV_FAIL_CODES, "stalled_early", "unreachable_recent", "timeout"):
                continue
            raise
        if moved.get("interrupted_by") or moved.get("dimension_changed"):
            raise Replan("接近营地箱的移动已中断或切维")
        check_context()
        status = settle_local_status(ex, state)
        if status.get("ready") is False or status.get("alive") is False:
            raise Replan("接近营地箱后角色未就绪")
        if not _grounded(ex, status):
            continue
        if _chest_opening_reach(ex, status, chest_pos):
            geometry = observe_chest_geometry(ex, chest_pos)
            check_context()
            if geometry is not None and geometry.openable:
                card_hit("C-1516", "专程走到营地箱开窗存黑曜石/钻石/备用镐")
                return geometry
    raise _DepositDeferred("营地存仓没有可达开箱站位，等待自然进入箱子近场")


def _reach_deposit_chest(ex: "Executor", state: "State", status: dict, chest_pos: Cell,
                         camp: Mapping, stand: Point3 | None):
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def check_context():
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("营地存仓被安全状态或世界变更中断")

    def openable_geometry(st):
        if not deposit_local_chests(state, st, {"target": chest_pos}) or not deposit_at_surface(ex, st, camp):
            return None
        geometry = observe_chest_geometry(ex, chest_pos)
        if geometry is not None and geometry.body not in _CONTAINER_BLOCKS:
            check_context()
            memo_for(state).remove_station("chest", chest_pos, dimension=scope[0], exact=True)
        return geometry if geometry is not None and geometry.openable else None

    start_cell = block_cell(status.get("pos"))
    geometry = openable_geometry(status)
    check_context()
    if geometry is None:
        raise _DepositDeferred("营地存仓等待已确认的地表可开箱机会")
    # 存仓仍先走原有短接近/观察机会语义；4.5 格放宽只用于接近后的开箱判定。
    if chest_in_opening_reach(ex, status, chest_pos):
        check_context()
        card_hit("C-217", "地表近箱已确认可开，原地存仓")
        return geometry
    if stand is None:
        # A deliberate ≤32-block stash trip has no pre-sampled one-step stand. Close chests keep
        # the short-approach/observed-access semantics; only beyond that radius is a walk worth it.
        if not (deposit_short_approach_worthwhile(compute_deposit_plan(state))
                and deposit_local_chests(state, status, {"target": chest_pos})
                and _DEPOSIT_RADIUS < eye_to_block_dist(status, chest_pos) <= STASH_TRIP_RADIUS):
            raise _DepositDeferred("等待自然进入营地箱可交互范围")
        geometry = yield from _walk_deposit_chest(ex, state, chest_pos)
        check_context()
        return geometry

    if recheck_deposit_stand(ex, status, chest_pos, stand):
        check_context()
        # Pathfinder can dig; the guarded control primitive uses one short pulse instead.
        card_hit("C-217", "选择已验证落脚点，只试一步无挖掘按键接近")
        try:
            yield from nav_control.control_step_to(ex, state, stand, max_steps=1)
        except Replan as exc:
            if _chest_failure(exc)[0] not in ("timeout", "move_timeout", "stalled"):
                raise
        else:
            status = settle_local_status(ex, state)
            check_context()
            reach_ok = (_chest_opening_reach(ex, status, chest_pos)
                        if block_cell(status.get("pos")) != start_cell
                        else chest_in_opening_reach(ex, status, chest_pos))
            if (_grounded(ex, status, force=True) and reach_ok
                    and (geometry := openable_geometry(status)) is not None):
                check_context()
                return geometry
    check_context()
    defer_deposit_approach(state, chest_pos)
    card_hit("C-217", "存仓短接近或落脚复核失败，等正常行程进入箱子近场")
    raise _DepositDeferred("营地存仓短接近失败，等待自然进入箱子近场")


def _reach_home_chest(ex: Executor, state: State, status: dict, room: HomeRoom, *,
                      withdraw: bool, local_only: bool):
    from .home_room import enter_home

    scope, epoch = state.world_scope(), ex._preempt_epoch
    cell, origin = room.chest, feet_pos(status)
    if withdraw_on_backoff(state, scope[0], cell, origin):
        raise _camp_access_blocked("室内固定箱正在退避")
    if withdraw:
        if not (withdraw_safe(state, status)
                and withdraw_route_allowed(state, status, scope[0], cell, origin)):
            raise Replan("当前站位不宜返家取箱")
    elif local_only:
        if not room.contains(origin) or _deposit_origin(state, status) is None:
            raise Replan("重启包只从室内安全站位开窗")
    elif home_storage_room(state, status) != room:
        raise _DepositDeferred("存仓等待安全可用的据点返程")

    if not local_only:
        try:
            status = yield from enter_home(ex, state, room)
        except Replan as exc:
            if _same_withdraw_context(ex, state, scope, epoch):
                record_withdraw_backoff(state, scope[0], cell, origin=origin)
                if isinstance(exc, EnvBlocked):
                    raise _camp_access_blocked(str(exc)) from exc
            raise
    safe = withdraw_safe(state, status) if withdraw else _deposit_origin(state, status) is not None
    if state.world_scope() != scope or ex._preempt_epoch != epoch or not safe or not room.contains(status.get("pos")):
        raise Replan("室内固定箱作业前站位或安全状态已变")
    geometry = observe_chest_geometry(ex, cell)
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("室内固定箱核验已中断")
    if geometry is not None and geometry.body != "chest":
        memo_for(state).remove_station("chest", cell, dimension=scope[0], exact=True)
        raise _camp_access_blocked("室内固定箱未在预留格确认")
    if (geometry is None or not geometry.openable or not _grounded(ex, status, force=True)
            or not chest_in_opening_reach(ex, status, cell)):
        record_withdraw_backoff(state, scope[0], cell, origin=origin, geometry=geometry)
        raise _camp_access_blocked("室内固定箱未确认有可开箱体、落脚与视线")
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("室内固定箱核验已中断")
    return geometry


def _backoff_window_timeout(
    ex: "Executor", state: "State", chest_pos: tuple[int, int, int], geometry: ChestGeometry | None,
    scope: tuple[str, int, int], epoch: int, exc: Replan,
) -> None:
    code, _ = _chest_failure(exc)
    if code in ("window_timeout", "no_window") and _same_withdraw_context(ex, state, scope, epoch):
        memo_for(state).invalidate_chest(chest_pos, dimension=scope[0], reason=code)
        record_withdraw_backoff(state, scope[0], chest_pos, geometry=geometry)


def _open_specific_chest(ex: Executor, state: State, chest_pos: Cell, *,
                         deposit_camp: Mapping | None = None, stand: Point3 | None = None,
                         local_only: bool = False, field_storage: bool = False):
    from .home_room import active_home

    status = state.refresh_status(ex.client, max_age_s=0)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    withdraw = deposit_camp is None and not local_only
    room = active_home(state, status)
    home = room if room is not None and chest_pos == room.chest else None
    if field_storage and field_work_blocker(state, status, home=home):
        raise Replan("野外箱作业前安全条件已变化")
    if home is not None:
        geometry = yield from _reach_home_chest(
            ex, state, status, home, withdraw=withdraw and not field_storage, local_only=local_only,
        )
    elif field_storage and (local_only or state.is_in_sealed_shelter() or chest_in_opening_reach(ex, status, chest_pos)):
        geometry = observe_chest_geometry(ex, chest_pos)
        if geometry is None or not geometry.openable:
            if geometry is None:
                record_withdraw_backoff(state, scope[0], chest_pos, origin=feet_pos(status))
                card_hit("C-1231", "箱体观测未确认，暂停从同一起步区开箱")
            else:
                record_withdraw_backoff(state, scope[0], chest_pos, geometry=geometry)
                if geometry.body not in _CONTAINER_BLOCKS:
                    memo_for(state).remove_station("chest", chest_pos, dimension=scope[0], exact=True)
            raise _camp_access_blocked("野外箱箱体或箱盖未确认可用")
        if not (_grounded(ex, status, force=True) and chest_in_opening_reach(ex, status, chest_pos)):
            record_withdraw_backoff(state, scope[0], chest_pos, origin=feet_pos(status))
            card_hit("C-1231", "已登记的近场箱不可原地开窗，记录同一起步区不可达")
            raise _camp_access_blocked("就地操作前未确认安全落地与箱体视线")
    elif local_only:
        geometry = observe_chest_geometry(ex, chest_pos)
        if (geometry is not None and geometry.body not in _CONTAINER_BLOCKS
                and state.world_scope() == scope and ex._preempt_epoch == epoch):
            memo_for(state).remove_station("chest", chest_pos, dimension=scope[0], exact=True)
        if (geometry is None or not geometry.openable or not _grounded(ex, status, force=True)
                or is_underground_in_mine(ex, state)):
            raise Replan("重启包存箱前未确认安全地表开箱站位")
        if not chest_in_opening_reach(ex, status, chest_pos):
            raise Replan("重启包只从当前站位开窗，不接近箱子")
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("重启包存仓被安全状态或世界变更中断")
    elif deposit_camp is None:
        geometry = yield from _reach_chest_for_withdraw(ex, state, status, chest_pos)
    else:
        geometry = yield from _reach_deposit_chest(ex, state, status, chest_pos, deposit_camp, stand)
        if _deposit_origin(state, _state_snap(state)) is None:
            raise _DepositDeferred("当前状态不宜进行营地存仓")
    if field_storage and (not _same_withdraw_context(ex, state, scope, epoch)
                          or field_work_blocker(state, _state_snap(state), home=home)):
        raise Replan("野外箱作业前安全条件已变化")
    target = {"pos": list(chest_pos)}
    try:
        view = yield from window_view(ex, target, retries=0)
    except Replan as exc:
        if withdraw:
            _backoff_window_timeout(ex, state, chest_pos, geometry, scope, epoch, exc)
        elif state.world_scope() == scope and ex._preempt_epoch == epoch:
            if (code := _chest_failure(exc)[0]) in ("window_timeout", "no_window"):
                memo_for(state).invalidate_chest(chest_pos, dimension=scope[0], reason=code)
                if code == "window_timeout":
                    record_deposit_failure(state, chest_pos, geometry)
        raise
    if withdraw and (view.get("interrupted_by") or not _same_withdraw_context(ex, state, scope, epoch)):
        raise Replan("营地取箱开窗被中断")
    if not withdraw and (view.get("interrupted_by") or view.get("dimension_changed")
                         or state.world_scope() != scope or ex._preempt_epoch != epoch):
        raise Replan("营地存仓开窗被中断")
    if not is_storage_window(view, geometry.body):
        memo_for(state).invalidate_chest(chest_pos, dimension=scope[0], reason="not_storage_window")
        raise Replan(f"打开的窗口 {view.get('window')!r} 不是存储容器")
    _record_opened_chest(ex, state, chest_pos, view, geometry, scope, epoch)
    if home is not None:
        card_hit("C-1241", "已从室内站位核实固定箱开窗")
    return chest_pos, target, view, geometry


def _find_or_create_camp_chest(
    ex: "Executor", state: "State", dim: str, *, skill_name: str, role: Optional[str] = None,
):
    status, memo = state.refresh_status(ex.client, max_age_s=0), memo_for(state)
    camp, chest_pos = memo.get_camp(dimension=dim), None
    preferred = (((camp.get("chests") or {}).get(role) if role else None) or camp.get("chest")) if isinstance(camp, Mapping) else None
    if preferred:
        cpos = block_cell(preferred)
        bname = bare(_observed_block(ex, cpos).get("name"))
        if bname in _CONTAINER_BLOCKS or (not bname and eye_to_block_dist(status, cpos) > INTERACT_EYE_REACH):
            chest_pos = cpos
        elif bname:
            memo.remove_station("chest", cpos, dimension=dim, exact=True)
    if chest_pos is None:
        scan = scan_blocks(ex, state, _CONTAINER_BLOCKS, radius=24, limit=6, skill_name=skill_name)
        if scan.get("ready") is False:
            raise Replan("世界区块加载尚未就绪，暂无法搜索营地箱子")
        fields = {tuple(half) for row in memo.chest_records(dimension=dim, include_invalid=True)
                  if row["role"] == "field" for half in row["cells"]}
        if blocks := sorted((b for b in scan.get("blocks") or () if block_cell(b["pos"]) not in fields),
                            key=lambda b: eye_to_block_dist(status, b["pos"])):
            chest_pos = block_cell(blocks[0]["pos"])
        else:
            status = state.refresh_status(ex.client, max_age_s=0)
            _require_camp_chest_stance(ex, state, status)
            yield from _ensure_chest_item(ex, state, dim)
            existing = [block_cell(p) for p in ((camp.get("chests") or {}).values() if isinstance(camp, Mapping) else ())]
            existing.extend(fields)
            chest_pos = yield from _place_with_protection_retry(ex, state, "chest", dim, require_top_air=True, avoid_chests=existing)
    return chest_pos


def _storage_slots(view: dict, geometry: ChestGeometry) -> int:
    kind = bare(view.get("window"))
    double = kind in ("generic_9x6", "large_chest", "double_chest") or (
        kind in ("chest", "trapped_chest") and geometry.kind in ("left", "right")
    )
    return 54 if double else 27


def _deposit_rows(
    ex: "Executor", state: "State", cell: Cell, target: dict, view: dict, geometry: ChestGeometry,
    items: Sequence[str], pending: dict[str, int], moved: dict[str, int], capacity: _DepositCapacity, *,
    before_put=None, on_stock=None,
):
    slots = _storage_slots(view, geometry)
    for item in items:
        available, room = deposit_limits(state.refresh_inventory(ex.client), view, item, slots)
        if (requested := min(pending[item], available)) <= 0:
            del pending[item]
            continue
        if room <= 0:
            card_hit("C-311", "箱内无可用堆叠或空槽，跳过本笔存仓")
            continue
        put_qty = min(requested, room)
        if put_qty < requested:
            card_hit("C-311", "按箱内实际剩余容量缩减存仓数量")
        if before_put is not None:
            before_put()
        try:
            res = yield from put_window_item(
                ex, state, target, item, put_qty, to="container", view=view, allow_partial=True,
            )
        except Replan as exc:
            code, _ = _chest_failure(exc)
            text = str(exc).casefold()
            if code and (code in ("section_full", "container_full", "inventory_full")
                         or "destination full" in text or "container full" in text or "已满" in text):
                capacity.mark_full(cell)
                card_hit("C-325", "服务端拒绝存仓：记录该箱已满，转查其他仓位")
                yield rec("camp_deposit_full", pos=list(cell), item=item)
                # A rejection need not prove the put had no effect. Do not resend anything
                # already removed from the bag, and count it only if the chest confirms it.
                state.refresh_inventory(ex.client)
                removed = min(requested, max(0, available - state.count(item)))
                if removed:
                    observed = yield from window_view(ex, target)
                    growth = window_amount(observed, "container", item) - window_amount(view, "container", item)
                    if (stored := min(removed, growth)) > 0:
                        moved[item] = moved.get(item, 0) + stored
                    view = observed
                    if on_stock is not None:
                        on_stock(view)
                    if removed == requested:
                        del pending[item]
                    else:
                        pending[item] = requested - removed
                break
            raise
        actual = res.get("count", put_qty)
        view, moved[item] = res["view"], moved.get(item, 0) + actual
        if on_stock is not None:
            on_stock(view)
        if actual == requested:
            del pending[item]
        else:
            pending[item] = requested - actual
        if actual < put_qty:
            capacity.mark_full(cell)
            card_hit("C-568", "部分存仓已确认，记录该箱已满并停止向该箱投放")
            yield rec("camp_deposit_full", pos=list(cell), item=item)
            break
    return view


def _store_pressure_rows(ex: Executor, state: State, cell: Cell, dim: str,
                         capacity: _DepositCapacity, *, local_only: bool = False, shaft_stock: bool = False):
    from .home_room import active_home

    _, target, view, geometry = yield from _open_specific_chest(ex, state, cell, field_storage=True, local_only=local_only)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    pending, moved = dict(compute_field_deposit_plan(state)), {}
    if shaft_stock:
        for item, keep in SHAFT_SEAL_CARRY.items():
            if item not in pending:
                continue
            if surplus := min(pending[item], max(0, state.count(item) - keep)):
                pending[item] = surplus
            else:
                del pending[item]
    room = active_home(state, _state_snap(state))
    home = room if room is not None and room.chest == cell else None

    def check():
        fresh = state.refresh_status(ex.client, max_age_s=0)
        if (not _same_withdraw_context(ex, state, scope, epoch) or field_work_blocker(state, fresh, home=home)
                or (home is not None and not home.contains(fresh.get("pos")))
                or not chest_in_opening_reach(ex, fresh, cell)):
            raise Replan("野外存仓期间站位或安全条件已变化")

    def save_stock(observed):
        if state.world_scope() == scope:
            _save_chest_view(state, dim, cell, observed, "deposit")

    try:
        yield from _deposit_rows(ex, state, cell, target, view, geometry, tuple(pending), pending, moved, capacity,
                                 before_put=check, on_stock=save_stock)
    except Replan as exc:
        if state.world_scope() == scope and ex._preempt_epoch == epoch:
            if (code := _chest_failure(exc)[0]) in ("no_window", "window_timeout"):
                memo_for(state).invalidate_chest(cell, dimension=dim, reason=code)
        raise
    if pending:
        capacity.mark_full(cell)
    return moved


_SHAFT_STASH_MISS: WeakKeyDictionary[State, tuple[tuple, Cell, float]] = WeakKeyDictionary()


def stash_in_diamond_shaft(ex: Executor, state: State, *, protected: set[Cell], shaft: Cell):
    """Store surplus at eye reach only; never route to a remote chest or reshape the shaft."""
    from .home_room import active_home

    status = state.refresh_status(ex.client, max_age_s=0)
    if field_work_blocker(state, status) or not compute_field_deposit_plan(state):
        return False
    scope, epoch = state.world_scope(), ex._preempt_epoch
    dim = scope[0]
    before = empty_slot_count(state)
    capacity = _DEPOSIT_CAPACITY.setdefault(state, {}).setdefault(dim, _DepositCapacity())
    for _, cell in pressure_chests(state, status, full=_full_cells(capacity)):
        if not chest_in_opening_reach(ex, status, cell):
            continue
        try:
            moved = yield from _store_pressure_rows(ex, state, cell, dim, capacity, local_only=True, shaft_stock=True)
        except EnvBlocked:
            if state.world_scope() != scope or ex._preempt_epoch != epoch:
                raise
            continue
        if moved:
            card_hit("C-1343", "原 C-1330：井下原地使用已核验的近场箱存放富余物资")
            if (empty_slot_count(state) or 0) > (before or 0):
                return True

    if (not _has_chest_or_materials(state) or not _can_open_craft_slot(state, home=True)
            or active_home(state, status) is not None):
        return False
    miss = _SHAFT_STASH_MISS.get(state)
    if miss is not None and miss[:2] == (scope, shaft) and miss[2] > monotonic():
        return False
    if memo_for(state).recent_field_chest(feet_pos(status), dimension=dim, radius=4.5):
        return False
    if not field_stash_site_available(ex, state, status, local_route=protected):
        _SHAFT_STASH_MISS[state] = scope, shaft, monotonic() + _FIELD_STASH_RETRY_S
        return False

    def placed(cell, _block):
        memo_for(state).record_field_chest(cell, dimension=dim, **_chest_location(ex, state))
        card_hit("C-1343", "原 C-1330：原地放置并登记井下工作箱，不返地表")

    try:
        yield from open_craft_slot(ex, state, local_route=protected)
        yield from _ensure_chest_item(ex, state, dim, local_only=True, field_stash=True, local_route=protected)
        cell = yield from place_field_fixture(ex, state, "chest", on_confirmed=placed, local_route=protected)
        yield from _store_pressure_rows(ex, state, cell, dim, capacity, local_only=True, shaft_stock=True)
    except EnvBlocked:
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise
    return (empty_slot_count(state) or 0) > (before or 0)


def _expand_camp_storage(ex: "Executor", state: State, dim: str, chests: set[Cell]):
    status = state.refresh_status(ex.client, max_age_s=0)
    if (not withdraw_safe(state, status) or not _grounded(ex, status)
            or not any(eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH for cell in chests)
            or not _has_chest_or_materials(state)):
        return None
    avoid = tuple(chests)
    try:
        # Check the site before spending wood on a box we cannot place.
        status = _require_camp_chest_stance(ex, state, status)
        _find_place_spot(ex, status, for_chest=True, avoid_chests=avoid)
        yield from _ensure_chest_item(ex, state, dim, local_only=True)
        status = state.refresh_status(ex.client, max_age_s=0)
        if not withdraw_safe(state, status) or not _grounded(ex, status):
            return None
        return (yield from _place_with_protection_retry(ex, state, "chest", dim, avoid_chests=avoid, local_only=True))
    except EnvBlocked:
        return None
    except Replan as exc:
        if _chest_failure(exc)[0] not in ("protected_region", "inventory_full"):
            raise
        return None


def _withdraw_from_view(
    ex: Executor, state: State, target: dict, view: dict, moved: dict[str, int], *, kit: Mapping | None,
    plan: list[tuple[str, int]] | None = None, on_stock=None,
):
    if plan is None:
        plan = compute_withdraw_plan(state, _aggregate_container(view), restart_kit=kit, allow_restart=False)
    for item, qty in plan:
        try:
            res = yield from take_container_item(ex, state, target, "container", item, qty, view=view, view_retries=0)
        except Replan as exc:
            if failure(exc)[0] == "inventory_full" or "inventory_full" in str(exc):
                break
            raise
        view = res["view"]
        if on_stock is not None:
            on_stock(view)
        if (got := int(res.get("count", 0) or 0)) > 0:
            moved[item] = moved.get(item, 0) + got
        if res.get("inventory_full"):
            break
    return view


def _transfer_restart(
    ex: Executor, state: State, cell: Cell, target: dict, view: dict,
    rows: Sequence[tuple[str, int]], tagged: Mapping[str, int], *, putting: bool,
):
    """Apply one window batch. Reserve only the quantity confirmed by its post-action view (§4.9)."""
    stock = _aggregate_container(view)
    memo, scope, epoch = memo_for(state), state.world_scope(), ex._preempt_epoch
    op, area, sign = ("put", "to", 1) if putting else ("take", "from", -1)
    ops = [{"op": op, area: "container", "item": item, "count": qty} for item, qty in rows]

    def reconcile(after):
        if not isinstance(after, dict) or not is_storage_window(after):
            return None
        if state.world_scope() != scope:
            raise Replan("重启包窗口操作期间世界已变更")
        observed = _aggregate_container(after)
        _save_chest_view(state, scope[0], cell, after, "deposit" if putting else "withdraw")
        moved = {item: min(qty, delta) for item, qty in rows
                 if (delta := sign * (observed.get(item, 0) - stock.get(item, 0))) > 0}
        if moved:
            counts = dict(tagged)
            for item, qty in moved.items():
                counts[item] = counts.get(item, 0) + sign * qty
            counts = {item: min(qty, observed[item]) for item, qty in counts.items() if qty > 0 and observed.get(item, 0)}
            memo.update_camp_restart_kit(cell, counts)
            card_hit("C-197", f"{'就地存入' if putting else '清包后取出'}开荒重启包：{moved}")
        return moved

    try:
        receipt = ex.window_act(target, ops, stop_on=["hurt", "death"])
    except Replan as exc:
        code, extra = _chest_failure(exc)
        if code and "window" in extra:
            reconcile(extra["window"])
            yield rec("window_act", target=target, error_code=code, error=extra)
        raise
    moved = reconcile(receipt.get("window"))
    yield rec("window_act", receipt, target=target)
    if (receipt.get("interrupted_by") or receipt.get("dimension_changed")
            or state.world_scope() != scope or ex._preempt_epoch != epoch):
        raise Replan("重启包窗口操作已中断")
    if moved is None:
        moved = reconcile((yield from window_view(ex, target, retries=0)))
    return moved or {}


def _auto_equip_withdrawn(ex: "Executor", state: "State", withdrawn: Mapping[str, int]):
    """取出护甲与盾牌后立刻穿戴到位，防止重生后空身出营。"""
    inv = refresh_inventory(ex, state)
    armor = inv.get("armor") if isinstance(inv.get("armor"), Mapping) else {}
    offhand = bare((inv.get("offhand") or {}).get("name")) if isinstance(inv.get("offhand"), Mapping) else ""
    for item in withdrawn:
        slot = armor_equip_slot_for(item)
        if not slot or state.count(item) < 1:
            continue
        cur = armor.get(slot) or (armor.get("chest") if slot == "torso" else None)
        if (slot == "off-hand" and offhand == "shield") or (isinstance(cur, Mapping) and bare(cur.get("name")) == bare(item)):
            continue
        try:
            yield rec("equip", ex.equip(item, slot), item=item, slot=slot)
            refresh_inventory(ex, state)
        except Replan:
            continue


@register
class ManageCampChest(Skill):
    name, goal, verified, cooldown_s = "manage_camp_chest", "camp:{mode}", "live", 10.0
    description = "在营地建箱存物资、满包就地建箱、取补给或受控捡尸"
    params = {
        "mode": Param(str, "营地操作模式", default="deposit", choices=(
            "deposit", "withdraw", "setup", "recover_corpse", "deposit_restart", NETHER_BACKUP_MODE, FIELD_STASH_MODE,
        )),
        "item": Param(str, "箱内取回物品", default="auto", internal=True),
        "count": Param(int, "取回后需随身持有的数量", default=1, min=1, max=64, internal=True),
    }

    def __init__(self, **args):
        super().__init__(**args)
        if self.args["mode"] != "withdraw" or self.args["item"] == "auto":
            del self.args["item"], self.args["count"]

    @classmethod
    def material_plan(cls, args: dict, state: State) -> tuple[tuple[str, int, str], ...]:
        return deposit_material_plan(state) if args["mode"] in ("deposit", NETHER_BACKUP_MODE) else ()

    @classmethod
    def blocked(cls, state: "State") -> str:
        st = _state_snap(state)
        if st.get("ready") is False or st.get("alive") is False:
            return "世界加载尚未就绪" if st.get("ready") is False else "角色未存活，无法操作营地箱子"
        dim, memo = _state_dim(state), memo_for(state)
        camp = memo.get_camp(dimension=dim)
        has_camp_chest = (isinstance(camp, Mapping) and bool(camp.get("chest") or camp.get("chests"))) or memo.has_station("chest", dimension=dim)
        if has_camp_chest or _has_chest_or_materials(state) or inventory_pressure(state):
            return ""
        if any(death["status"] == "pending" and death["lost_items"] for death in memo.death_ledger(dimension=dim)):
            return ""
        return "当前既无营地箱与造箱木材，也无可执行的受控捡尸记录"

    @staticmethod
    def _can_setup(state: "State", dim: str, camp: Mapping) -> bool:
        if not _has_chest_or_materials(state):
            return False
        if "home_room" in camp:
            st = _state_snap(state)
            room = home_storage_room(state, st)
            return bool(room and room.chest not in camp_chests(camp).values()
                        and not withdraw_on_backoff(state, dim, room.chest, feet_pos(st)))
        chests = camp.get("chests") or {}
        if camp.get("chest") or chests:
            if camp.get("shelter_tier", 0) < 1 or ("vault" in chests and "bulk" in chests):
                card_hit("C-331", "现有营地箱无需扩建，禁用 setup")
                return False
        elif dim == "overworld":
            try:
                pos = feet_pos(_state_snap(state))
            except Replan:
                return False
            if is_in_known_mine(state, pos):
                card_hit("C-331", "已知矿道内无营地箱，禁止 setup 建主营地箱")
                return False
        return True

    @classmethod
    def menu_entry(cls, state: "State") -> tuple[str, dict[str, Param]]:
        reason = cls.blocked(state)
        if reason:
            return reason, cls.params
        mode = cls.params["mode"]
        available = []
        for choice in mode.choices:
            if choice in ("deposit_restart", NETHER_BACKUP_MODE):
                continue  # Only rules may select a purpose-specific backup deposit.
            if cls._can_start_mode(state, choice):
                available.append(choice)
            elif choice != "setup":  # Setup already has its own menu gate.
                card_hit("C-579", f"战术菜单隐藏当前不可启动的营地操作：{choice}")
        if not available:
            return "建箱、存仓、取箱和受控捡尸均不满足当前启动条件", {}
        return "", {"mode": replace(mode, choices=tuple(available),
                                    default=mode.default if mode.default in available else REQUIRED)}

    @property
    def withdraw_item(self) -> str:
        return bare(self.args.get("item"))

    def can_start(self, state: "State") -> bool:
        mode = self.args["mode"]
        if mode == "withdraw" and self.withdraw_item:
            return bool(withdraw_targets(state, item=self.args["item"], count=self.args["count"]))
        if mode == FIELD_STASH_MODE:
            return self._can_start_mode(state, mode)
        if mode == "deposit_restart":
            site = restart_deposit_site(state)
            capacity = _DEPOSIT_CAPACITY.get(state, {}).get("overworld")
            if not site:
                return False
            full = capacity.restart_full if capacity else None
            return not full or full[0] != site.cell or full[1] <= monotonic()
        if mode == "recover_corpse":
            self.corpse_plan = plan_corpse_recovery(state, _state_snap(state))
            return self.corpse_plan is not None
        if mode != "withdraw" and self.blocked(state):
            return False
        return self._can_start_mode(state, mode)

    @classmethod
    def _can_start_mode(cls, state: "State", mode: str) -> bool:
        if mode == "withdraw":
            return bool(withdraw_targets(state))
        dim, memo = _state_dim(state), memo_for(state)
        if mode == "setup":
            return cls._can_setup(state, dim, memo.get_camp(dimension=dim) or {})
        if mode == FIELD_STASH_MODE:
            if not inventory_pressure(state):
                return False
            capacity = _DEPOSIT_CAPACITY.get(state, {}).get(dim)
            if reason := field_stash_blocker(state, full=_full_cells(capacity)):
                card_hit("C-1134", f"野外放箱条件不满足：{reason}")
                return False
            return True
        if mode in ("deposit", NETHER_BACKUP_MODE):
            camp = memo.get_camp(dimension=dim) or {}
            chests = camp_chests(camp)
            if mode == NETHER_BACKUP_MODE and (
                dim != "overworld" or not is_near_camp(state, max_dist=_NETHER_CAMP_DIST)
                or memo.camp_has_recovery_kit(dimension=dim)
            ):
                return False
            if mode == "deposit" and _pressure_deposit_candidates(state, _state_snap(state), chests):
                return True
            if mode in ("deposit", NETHER_BACKUP_MODE) and storage_wait_active(state):
                card_hit("C-1546", "同一站位刚抛出存仓等待，短窗内不重派营地存仓")
                return False
            if not chests or not (plan := _deposit_plan(state, mode)):
                return False
            capacity = _DEPOSIT_CAPACITY.get(state, {}).get(dim)
            if capacity and capacity.retry_at and capacity.waiting(state, set(chests.values())):
                card_hit("C-325", "满仓冷却中，跳过存仓派发")
                return False
            if all(deposit_chest_fused(state, cell) for cell in chests.values()):
                card_hit("C-329", "营地箱连续两次开窗失败，熔断挡住存仓派发")
                return False
            st = _state_snap(state)
            if not (local := deposit_local_chests(state, st, chests)):
                if _deposit_origin(state, st) is not None:
                    card_hit("C-217", "尚未返表或不在营地近场，保留待存物资而不派发")
                return False
            if "home_room" in camp:
                if home_storage_room(state, st) is None:
                    card_hit("C-1546", "据点返家路线不可用，不用附近异位箱顶替存仓")
                else:
                    full = _full_cells(capacity) if not (capacity and capacity.retry_at) else ()
                    return any(not deposit_chest_fused(state, cell) and cell not in full for cell in local.values())
            access = observed_deposit_access(state, st)
            allow_short = mode == "deposit" and deposit_short_approach_worthwhile(plan)
            if any(cell in access and (access[cell] is None or allow_short) for cell in local.values()):
                return True
            # Before nightfall or a mine descent a ≤32-block detour to the camp chest is worthwhile
            # even without a pre-sampled one-step opening stand.
            if not (mode == "deposit" and allow_short and stash_trip_chests(state, st, chests)):
                return False
            if not stash_surface_stand(state, st, camp):
                card_hit("C-1546", "32 格内专程存仓缺少地表证据，不派发")
                return False
            return True
        return mode == "recover_corpse" and plan_corpse_recovery(state, _state_snap(state)) is not None

    def mark_failed(self, *, cooldown_s: Optional[float] = None) -> None:
        if not getattr(self, "_waiting_for_storage", False):
            super().mark_failed(cooldown_s=cooldown_s)
            return
        if getattr(self, "_deferred_storage", False) and (state := getattr(self, "_deposit_state", None)) is not None:
            note_storage_wait(state)

    def _run_setup(self, ex: "Executor", state: "State", dim: str, memo: Any):
        from .home_room import ensure_home_fixture

        if dim == "overworld" and memo.get_home_room() is not None:
            status = state.refresh_status(ex.client, max_age_s=0)
            if (room := home_storage_room(state, status)) is None:
                raise Replan("当前没有安全可用的室内据点返程")
            chest = yield from ensure_home_fixture(ex, state, room, "chest")
            if chest is None:
                raise EnvBlocked("室内固定箱缺少制作材料", missing_predicate="camp_chest_materials",
                                 searched_volume="背包木板与原木", wake_on="inventory_changed")
            self._op_result = {"mode": "setup", "chest": list(chest), "chests": {"kit": list(chest)}}
            return
        chest_pos = yield from _find_or_create_camp_chest(ex, state, dim, skill_name=self.name, role="kit")
        _sync_camp_memo(memo, dim, chest_pos, role="kit")
        camp = memo.get_camp(dimension=dim) or {}
        chests = dict(camp.get("chests") or {"kit": list(chest_pos)})
        if int(camp.get("shelter_tier", 0)) >= 1:
            for role in ("vault", "bulk"):
                if role in chests:
                    continue
                refresh_inventory(ex, state)
                if not _has_chest_or_materials(state):
                    break
                yield from _ensure_chest_item(ex, state, dim)
                existing = [block_cell(p) for p in chests.values()]
                try:
                    rpos = yield from _place_with_protection_retry(ex, state, "chest", dim, require_top_air=True, avoid_chests=existing)
                except EnvBlocked:
                    break
                chests[role] = list(rpos)
                _sync_camp_memo(memo, dim, rpos, role=role, shelter_tier=2 if len(chests) >= 3 else None)
        self._op_result = {"mode": "setup", "chest": list(chest_pos), "chests": chests}

    def _run_field_stash(self, ex: Executor, state: State, status: dict, dim: str, memo: Any):
        from .home_room import active_home, ensure_home_fixture

        capacity = _DEPOSIT_CAPACITY.setdefault(state, {}).setdefault(dim, _DepositCapacity())
        if not inventory_pressure(state):
            raise Replan("背包已腾出空间，不再需要野外箱")
        if reason := field_stash_blocker(state, status, full=_full_cells(capacity)):
            card_hit("C-1134", f"执行前取消野外放箱：{reason}")
            raise Replan(reason)
        before = empty_slot_count(state)
        room = home_storage_room(state, status)
        if room is None:
            if active_home(state, status) is not None:
                raise Replan("返家条件已改变，不另放野外箱")
            status = _require_camp_chest_stance(ex, state, status)
            if state.count("chest") == 0 and not field_stash_site_available(ex, state, status):
                card_hit("C-1327", "造箱前确认无野外箱落点，跳过清槽与合成")
                raise field_stash_unavailable(state, status)
        yield from open_craft_slot(ex, state, room=room)
        if room is None:
            try:
                yield from _ensure_chest_item(ex, state, dim, local_only=True, field_stash=True)
            except EnvBlocked as exc:
                if exc.missing_predicate != "station_ready:crafting_table":
                    raise
                raise field_stash_unavailable(state, state.st, str(exc)) from exc

        def placed(cell, _block):
            memo.record_field_chest(cell, dimension=dim, **_chest_location(ex, state))
            card_hit("C-1134", "已确认放置野外箱并独立登记，不改主营地")

        if room is None:
            cell = yield from place_field_fixture(ex, state, "chest", on_confirmed=placed)
        else:
            cell = yield from ensure_home_fixture(ex, state, room, "chest")
            if cell is None:
                raise Replan("室内固定箱缺少制作材料")
        moved = yield from _store_pressure_rows(ex, state, cell, dim, capacity, local_only=True)
        after = empty_slot_count(state)
        freed = after - before if before is not None and after is not None else None
        if moved:
            if room is None:
                card_hit("C-1134", f"野外箱腾出 {freed} 格，存入 {moved}")
            else:
                card_hit("C-1241", f"优先用室内固定箱腾出 {freed} 格")
        else:
            raise Replan("野外箱未确认存入物资")
        self._op_result = {"mode": FIELD_STASH_MODE, "chest": list(cell), "deposited": moved}

    def _run_recover_corpse(self, ex: "Executor", state: "State", status: Mapping[str, Any], dim: str, memo: Any):
        plan = getattr(self, "corpse_plan", None)
        self._op_result = yield from recover_corpse(ex, state, status, dim, memo, death_id=plan.death_id if plan else None)

    def _run_restart_deposit(self, ex: Executor, state: State, memo: Any):
        site = restart_deposit_site(state)
        if site is None:
            raise Replan("不再位于可原地开窗的安全营地站位")
        cell = site.cell
        _, target, view, geometry = yield from _open_specific_chest(ex, state, cell, local_only=True)
        st = state.refresh_status(ex.client, max_age_s=0)
        refresh_inventory(ex, state)
        if (current := restart_deposit_site(state)) is None or current.cell != cell:
            raise Replan("开箱后重启包存仓条件已变")
        kit = restart_kit_for(memo.get_camp(dimension="overworld") or {}, cell)
        tagged = kit["items"] if kit else {}
        plan = compute_deposit_plan(state, restart_stock=tagged, restart_table=False)
        # Crafting tables only matter for a material kit; a tool deposit needs no additional probe.
        if not plan or not plan[0][0].endswith("_pickaxe"):
            plan = compute_deposit_plan(state, restart_stock=tagged, restart_table=local_restart_table(ex, state) is not None)
        if not plan or not _grounded(ex, st, force=True):
            raise Replan("实读箱存货与背包后无完整重启包可安全存入")

        occupied = len(view["sections"]["container"])
        need_slots = 0
        for item, qty in plan:
            available, merge_room = deposit_limits(state.inventory, view, item, occupied)
            if available < qty:
                raise Replan("重启包还有材料未确认可移入箱")
            need_slots += merge_room < qty
        if need_slots > _storage_slots(view, geometry) - occupied:
            capacity = _DEPOSIT_CAPACITY.setdefault(state, {}).setdefault("overworld", _DepositCapacity())
            capacity.restart_full = (cell, monotonic() + _FULL_RECHECK_S)
            raise Replan("营地箱无整份重启包所需空间，不拆包存")
        scope, epoch = state.world_scope(), ex._preempt_epoch
        try:
            moved = yield from _transfer_restart(ex, state, cell, target, view, plan, tagged, putting=True)
        except Replan as exc:
            if state.world_scope() == scope and ex._preempt_epoch == epoch:
                if (code := _chest_failure(exc)[0]) in ("window_timeout", "no_window"):
                    memo.invalidate_chest(cell, reason=code)
                    if code == "window_timeout":
                        record_deposit_failure(state, cell, geometry)
            raise
        if moved != dict(plan):
            raise Replan("箱存货未确认整份重启包入箱")
        clear_deposit_failure(state, cell)
        self._op_result = {"mode": "deposit_restart", "chest": list(cell), "deposited": moved}

    def _craft_restart_pick(self, ex: Executor, state: State, table: Cell | None):
        from .home_room import active_home, ensure_home_fixture

        if table is None:
            status = state.refresh_status(ex.client, max_age_s=0)
            if active_home(state, status) is not None:
                if (room := home_storage_room(state, status)) is None:
                    raise Replan("返家路线暂不安全可用，不另放临时工作台")
                table = yield from ensure_home_fixture(ex, state, room, "crafting_table")
                if table is None:
                    raise Replan("重启包制作缺室内工作台材料")
            else:
                _find_place_spot(ex, status, for_chest=False, require_top_air=False)
                yield from craft_recipe(ex, state, "crafting_table", goal_qty=1)
                table = yield from _place_with_protection_retry(
                    ex, state, "crafting_table", "overworld", require_top_air=False, local_only=True,
                )
                memo_for(state).record_station("crafting_table", table, dimension="overworld")
        yield from craft_recipe(ex, state, "stone_pickaxe", goal_qty=1, table_pos=table)

    def _run_deposit(self, ex: "Executor", state: State, status: dict, dim: str, memo: Any):
        mode = self.args["mode"]
        local_backup = mode == NETHER_BACKUP_MODE
        if local_backup and (dim != "overworld" or not is_near_camp(state, max_dist=_NETHER_CAMP_DIST)):
            raise _DepositDeferred("下界行前备份仅在主世界营地 32 格内顺手存仓")
        camp = memo.get_camp(dimension=dim) or {}
        all_chests = camp_chests(camp)
        if mode == "deposit" and (pressure := _pressure_deposit_candidates(state, status, all_chests)):
            access_error = None
            capacity = _DEPOSIT_CAPACITY.setdefault(state, {}).setdefault(dim, _DepositCapacity())
            scope, epoch = state.world_scope(), ex._preempt_epoch
            for _, cell in pressure:
                origin = feet_pos(_state_snap(state))
                if access_error is not None:
                    card_hit("C-1379", "前一箱不可达，尝试下一存仓候选")
                try:
                    moved = yield from _store_pressure_rows(ex, state, cell, dim, capacity)
                except EnvBlocked as exc:
                    if (exc.missing_predicate != CAMP_CHEST_ACCESS
                            or not _same_withdraw_context(ex, state, scope, epoch)):
                        raise
                    if not withdraw_on_backoff(state, dim, cell, origin):
                        record_withdraw_backoff(state, dim, cell, origin=origin)
                        card_hit("C-1379", "记录缺少开箱站位的容器退避")
                    access_error = exc
                    continue
                if moved:
                    card_hit("C-1134", "背包紧张时复用 32 格内已登记的箱子而不另造")
                    self._op_result = {"mode": mode, "chest": list(cell), "deposited": moved}
                    return
            if access_error is not None:
                if inventory_pressure(state) and not field_stash_blocker(state, full=_full_cells(capacity)):
                    card_hit("C-1379", "已登记箱均未能存入，暂停常规存仓并让下一拍选野外箱")
                    raise _camp_access_blocked(
                        "已登记箱无可达可存仓位，改为就地放野外箱", retry_after_s=CHEST_ACCESS_BACKOFF_S,
                    ) from access_error
                raise access_error
            raise Replan("附近已登记的箱子没有空间存入富余物资")
        plan = _deposit_plan(state, mode)
        if not plan:
            raise Replan("当前背包没有需要存入营地箱子的未预留富余物资")
        chests = deposit_local_chests(state, status, all_chests)
        if not chests:
            self._waiting_for_storage = True
            self._deferred_storage = True
            if _deposit_origin(state, status) is None:
                raise _DepositDeferred("当前状态不宜进行营地存仓")
            if all_chests:
                card_hit("C-217", "执行前拒绝地下或远处存仓，不走返表")
            raise _DepositDeferred("日常存仓等待返表并经过已知营地箱")
        known = set(all_chests.values())
        if known and all(deposit_chest_fused(state, cell) for cell in known):
            raise Replan("营地箱存仓已熔断")
        capacity = _DEPOSIT_CAPACITY.setdefault(state, {}).setdefault(dim, _DepositCapacity())
        if capacity.waiting(state, known):
            self._waiting_for_storage = True
            raise Replan("营地箱满，存仓冷却中")
        if capacity.retry_at and known <= capacity.known_chests:
            # A valuable gain or the deadline warrants checking capacity again.
            capacity.full_until.clear()
        capacity.retry_at = 0.0
        now = monotonic()
        capacity.full_until = {cell: until for cell, until in capacity.full_until.items() if cell in known and until > now}
        full = capacity.full_until

        pending, moved = dict(plan), {}
        tried: dict[Cell, set[str]] = {}
        access_blocks: dict[Cell, Replan] = {}
        primary = None
        observed = observed_deposit_access(state, status)
        can_move = (not local_backup and deposit_short_approach_worthwhile(plan)
                    and not any(stand is None and cell not in full for cell, stand in observed.items()))

        def deposit_at(cell: Cell, items: list[str]):
            nonlocal primary, can_move
            if not items or cell in full or cell in access_blocks:
                return
            if deposit_chest_fused(state, cell):
                card_hit("C-329", "有其他仓位时跳过已熔断的营地箱")
                return
            stand = observed.get(cell) if can_move else None
            if stand is not None:
                can_move = False
            scope, epoch = state.world_scope(), ex._preempt_epoch
            try:
                _, target, view, geometry = yield from _open_specific_chest(ex, state, cell, deposit_camp=camp, stand=stand)
            except _DepositDeferred as exc:
                access_blocks[cell] = exc
                return
            except Replan as exc:
                if (_chest_failure(exc)[0] not in ("window_timeout", "no_window")
                        or state.world_scope() != scope or ex._preempt_epoch != epoch):
                    raise
                access_blocks[cell] = exc
                return
            primary = primary or cell
            tried.setdefault(cell, set()).update(items)
            try:
                yield from _deposit_rows(
                    ex, state, cell, target, view, geometry, items, pending, moved, capacity,
                    on_stock=lambda observed: _save_chest_view(state, dim, cell, observed, "deposit")
                    if state.world_scope() == scope else None,
                )
            except Replan as exc:
                if state.world_scope() == scope and ex._preempt_epoch == epoch:
                    if (code := _chest_failure(exc)[0]) in ("window_timeout", "no_window"):
                        memo.invalidate_chest(cell, dimension=dim, reason=code)
                        if code == "window_timeout":
                            record_deposit_failure(state, cell, geometry)
                # A timed-out write may already have transferred items. Do not resend them to another box.
                raise
            if state.world_scope() == scope and ex._preempt_epoch == epoch:
                clear_deposit_failure(state, cell)
                clear_deposit_approach(state, cell)

        default_role = "kit" if "kit" in chests else next(iter(chests))
        preferred: dict[str, list[str]] = {}
        for item in pending:
            role = classify_chest_role(item)
            preferred.setdefault(role if role in chests else default_role, []).append(item)
        for role, items in preferred.items():
            yield from deposit_at(chests[role], items)
        for cell in chests.values():
            if not pending:
                break
            remaining = [item for item in pending if item not in tried.get(cell, ())]
            if remaining and cell not in full and cell not in access_blocks:
                card_hit("C-325", "首选仓位未收完，尝试另一营地箱")
                yield from deposit_at(cell, remaining)

        if pending:
            # A box can have no free slots but still accept another item's partial stack.
            # Only remember a local capacity miss once all still-pending rows were checked.
            for cell, items in tried.items():
                if cell not in full and pending.keys() <= items:
                    capacity.mark_full(cell)
                    card_hit("C-325", "观察确认有待存物资放不下，记录仓位容量不足")
            if not moved and access_blocks and not tried:
                self._waiting_for_storage = all(isinstance(exc, _DepositDeferred) for exc in access_blocks.values())
                self._deferred_storage = self._waiting_for_storage
                raise next(iter(access_blocks.values()))
            if full and not local_backup:
                expanded = (yield from _expand_camp_storage(ex, state, dim, known)) if "home_room" not in camp else None
                if expanded is not None:
                    index = next(i for i in range(1, len(all_chests) + 2) if f"{_CAMP_OVERFLOW_PREFIX}{i}" not in all_chests)
                    role = f"{_CAMP_OVERFLOW_PREFIX}{index}"
                    camp = memo.get_camp(dimension=dim)
                    memo.set_camp(camp["pos"], dimension=dim, chests={role: expanded})
                    known.add(expanded)
                    card_hit("C-325", "现有仓位容量不足，已就近扩建独立营地箱")
                    # Crafting the box may have consumed wood from the original surplus.
                    surplus = dict(compute_deposit_plan(state))
                    pending = {item: min(qty, surplus[item]) for item, qty in pending.items() if item in surplus}
                    yield from deposit_at(expanded, list(pending))
                if pending and (expanded is None or expanded in full):
                    capacity.known_chests = known
                    capacity.valuables = _carried_valuables(state)
                    capacity.retry_at = monotonic() + _FULL_RECHECK_S
                    card_hit("C-325", "无可用仓位且无法再扩箱，存仓冷却 180 秒")
                    if not moved:
                        self._waiting_for_storage = True
                        raise Replan("营地箱满，当前无法扩箱")
        if not moved:
            raise Replan("营地箱未能容纳任何计划物资")
        if memo.camp_has_recovery_kit(dimension=dim):
            memo.set_camp_kit_depleted(False, dimension=dim)
        self._op_result = {"mode": mode, "chest": list(primary), "deposited": moved}

    def run(self, ex: "Executor", state: "State"):
        self._op_result: Optional[dict[str, Any]] = None
        self._waiting_for_storage = False
        self._deferred_storage = False
        mode, status = self.args["mode"], state.refresh_status(ex.client, max_age_s=0)
        if status.get("ready") is False or status.get("alive") is False:
            raise Replan("世界未就绪或角色未存活，无法执行营地操作")
        dim, memo = bare(status.get("dimension") or "overworld").strip() or "overworld", memo_for(state)
        if mode in ("setup", "recover_corpse"):
            yield from (self._run_setup(ex, state, dim, memo) if mode == "setup" else self._run_recover_corpse(ex, state, status, dim, memo))
            return
        refresh_inventory(ex, state)
        if mode == FIELD_STASH_MODE:
            yield from self._run_field_stash(ex, state, status, dim, memo)
            return
        if mode in ("deposit", NETHER_BACKUP_MODE):
            self._deposit_state = state
            yield from self._run_deposit(ex, state, status, dim, memo)
            return
        if mode == "deposit_restart":
            yield from self._run_restart_deposit(ex, state, memo)
            return
        requested, wanted_count = self.withdraw_item, self.args.get("count", 1)
        targets = withdraw_targets(state, item=requested, count=wanted_count)
        if not targets:
            raise Replan("当前没有可派发的营地取箱目标")
        capacity = _DEPOSIT_CAPACITY.get(state, {}).get(dim)
        moved: dict[str, int] = {}
        restarted_pick = False
        primary_pos = None
        access_block = None
        open_error = None
        for role, cell in targets:
            field_box = role == "field"
            try:
                cpos, target, view, geometry = yield from _open_specific_chest(ex, state, cell, field_storage=field_box)
            except EnvBlocked as exc:
                if exc.missing_predicate != CAMP_CHEST_ACCESS:
                    raise
                access_block = exc
                continue
            except Replan as exc:
                if _chest_failure(exc)[0] not in ("window_timeout", "no_window"):
                    raise
                open_error = exc
                continue
            if access_block is not None:
                card_hit("C-280", "首选营地箱不可用，改从另一个可达仓位取补给")
            primary_pos = primary_pos or cpos
            scope, epoch = state.world_scope(), ex._preempt_epoch
            before = sum(moved.values())

            def save_stock(observed):
                if state.world_scope() == scope:
                    _save_chest_view(state, dim, cpos, observed, "withdraw")

            stock = _aggregate_container(view)
            if requested and int(stock.get(requested, 0)) <= 0:
                # 开箱已在 _record_opened_chest 按实读内容更新台账；这里标记“台账与实际不符”的退路。
                card_hit("C-1526", f"开箱未见台账中的 {requested}，按实读存货退回采集路线")
            row = memo.chest_record(cpos, dimension=dim)
            camp = memo.get_camp(dimension=dim) or {}
            kit = restart_kit_for(camp)
            if kit is not None and (row is None or kit["cell"] not in row["cells"]):
                kit = None
            try:
                if requested or field_box:
                    if requested:
                        reserved = kit["items"].get(requested, 0) if kit else 0
                        qty = min(stock.get(requested, 0) - reserved, wanted_count - state.count(requested))
                        plan = [(requested, qty)] if qty > 0 else []
                    else:
                        plan = compute_withdraw_plan(state, stock, allow_restart=False)
                    if plan:
                        yield from _withdraw_from_view(ex, state, target, view, moved, kit=kit,
                                                       plan=plan, on_stock=save_stock)
                    if field_box and sum(moved.values()) > before:
                        card_hit("C-1134", f"从野外箱取回 {requested or '缺少的补给'}")
                elif restart := restart_withdraw_plan(state, stock, kit):
                    free = empty_slot_count(state)
                    if free is not None and free < sum(not state.count(item) for item, _ in restart):
                        raise Replan("背包未留足整份重启包空间")
                    pack = dict(restart)
                    materials = "cobblestone" in pack
                    table = local_restart_table(ex, state) if materials else None
                    if not _same_withdraw_context(ex, state, scope, epoch):
                        raise Replan("重启包取用已中断")
                    received = yield from _transfer_restart(
                        ex, state, tuple(kit["cell"]), target, view, tuple(reversed(restart)), kit["items"], putting=False,
                    )
                    if received != pack:
                        raise Replan("箱存货未确认整份重启包取出")
                    refresh_inventory(ex, state)
                    for item, qty in received.items():
                        moved[item] = moved.get(item, 0) + qty
                    if capacity is not None:
                        capacity.full_until.pop(cpos, None)
                        capacity.retry_at = 0.0
                        if capacity.restart_full and capacity.restart_full[0] == cpos:
                            capacity.restart_full = None
                    if materials and (table is not None or any(p in pack for p in _PLANK_ITEMS)):
                        if not _same_withdraw_context(ex, state, scope, epoch):
                            raise Replan("已取出重启包材料，但当前不宜原地合成")
                        yield from self._craft_restart_pick(ex, state, table)
                        restarted_pick = True
                        card_hit("C-197", "清包后用营地重启包就地合成石镐")
                    break
                else:
                    yield from _withdraw_from_view(ex, state, target, view, moved, kit=kit, on_stock=save_stock)
            except Replan as exc:
                _backoff_window_timeout(ex, state, cpos, geometry, scope, epoch, exc)
                raise
            if capacity is not None and sum(moved.values()) > before:
                if capacity.restart_full and capacity.restart_full[0] == cpos:
                    capacity.restart_full = None
                if capacity.full_until.pop(cpos, None) is not None or capacity.retry_at:
                    capacity.retry_at = 0.0
                    card_hit("C-325", "取箱释放仓位，重新允许存仓")
            if requested:
                if state.count(requested) >= wanted_count:
                    break
            elif (sum(moved.values()) > before if field_box else not needs_camp_withdraw(state)):
                break
        if access_block is not None and not moved:
            raise access_block
        if open_error is not None and not moved:
            raise open_error
        if requested and not moved:
            raise Replan(f"台账箱未确认取回 {requested}")
        if moved:
            yield from _auto_equip_withdrawn(ex, state, moved)
        if not requested and camp and not memo.camp_has_recovery_kit(dimension=dim):
            memo.set_camp_kit_depleted(True, dimension=dim)
        self._op_result = {
            "mode": mode, "chest": list(primary_pos), "withdrawn": moved, "restarted_pick": restarted_pick,
        }

    def verify_done(self, state: "State", before_counts: Optional[dict[str, int]] = None) -> str:
        mode, dim, memo = self.args["mode"], _state_dim(state), memo_for(state)
        camp, res = memo.get_camp(dimension=dim), getattr(self, "_op_result", None)
        if mode == "recover_corpse":
            if not isinstance(res, Mapping) or res.get("mode") != "recover_corpse":
                return "尚未完成受控捡尸流程"
            return "" if memo.corpse_status(dim, res["death_id"]) in ("pending", "recovered") else "回收记录已失效"
        if (mode == "setup" and (not isinstance(camp, Mapping) or not (camp.get("chest") or camp.get("chests")))):
            return "未确认营地箱子登记到世界记忆"
        if mode == "setup":
            if "home_room" in camp and (not res or camp_chests(camp).get("kit") != tuple(res["chest"])):
                return "未确认室内箱登记在固定格"
            return ""
        if not isinstance(res, Mapping) or res.get("mode") != mode:
            return f"尚未完成营地箱子 {mode} 操作"
        if mode in ("deposit", "deposit_restart", NETHER_BACKUP_MODE, FIELD_STASH_MODE):
            if mode == FIELD_STASH_MODE:
                cell = tuple(res["chest"])
                if cell not in memo.field_chests(dimension=dim) and cell not in camp_chests(camp or {}).values():
                    return "未确认野外箱或室内固定箱登记到世界记忆"
            deposited = res.get("deposited") or {}
            if not deposited:
                return "尚未确认向营地箱子存入物资"
            return "存箱后背包中未确认对应物资减少" if (before_counts is not None and not any(state.count(k) < before_counts.get(k, 0) for k in deposited)) else ""
        if res.get("restarted_pick"):
            return "" if state.count("stone_pickaxe") else "取出重启包后未确认石镐产出"
        withdrawn = res.get("withdrawn") or {}
        return "取箱后背包中未确认补给物资增加" if (before_counts is not None and withdrawn and not any(state.count(k) > before_counts.get(k, 0) for k in withdrawn)) else ""
