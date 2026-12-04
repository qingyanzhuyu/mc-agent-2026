"""Furnace load, inspect and collection as separate bounded steps."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from math import inf

from ..cardhit import card_hit
from ..client import _is_falling_block
from ..runtime import Executor, Replan, State, _dry_grounded
from .base import failure, rec
from .camp_plan import empty_slot_count
from .declutter import (
    _PLAIN_FIELDS, aim_open_throw_direction, drop_junk_in_place, drop_with_pickup_tracking,
    pickup_backoff_remaining, select_junk,
)
from .items import AIR, STONE_OR_BETTER_PICKS, bare
from .observations import refresh_inventory
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block
from .voxel_cache import Cell, get_cached_blocks
from .windows import (
    _output_take_scope, _positive_count, _put, _take, window_amount, window_section, window_view,
)


def _furnace_has_room(state: State, view: dict, section: str, item: str, count: int) -> bool:
    if empty_slot_count(state):
        return True  # The furnace section holds at most one stack.
    slots = window_section(view, section)
    if len(slots) != 1 or not slots[0].keys() <= _PLAIN_FIELDS:
        return False  # Same-name stacks may have incompatible components.
    sizes = [
        row["count"] for row in state.inventory.get("items") or ()
        if isinstance(row, Mapping) and bare(row.get("name")) == item
        and row.keys() <= _PLAIN_FIELDS and type(row.get("count")) is int and row["count"] > 0
    ]
    if section == "output":
        # §4.9: the entire vanilla smelting output must fit, even for a smaller request.
        count = slots[0]["count"]
        limit = 64
    elif item == "bucket":
        limit = 16
    elif item in ("coal", "charcoal"):
        limit = 64
    else:
        # Other fuels include nonstackable items. Use only an observed lower bound.
        limit = max(max(sizes, default=0), slots[0]["count"])
    return sum(max(0, limit - size) for size in sizes) >= count


def _slot_clearing_drops(
    state: State, excluded: set[str], *, aggressive: bool,
) -> tuple[int, list[tuple[int, str]], set[str]]:
    excess = {name: count for name, count in select_junk(state, aggressive=aggressive) if name not in excluded}
    stacks: dict[str, list[int]] = {}
    for row in state.inventory.get("items") or ():
        if isinstance(row, Mapping) and (name := bare(row.get("name"))) in excess:
            stacks.setdefault(name, []).append(row["count"])
    narrow = []
    partial_only = set()
    for name, sizes in stacks.items():
        sizes.sort()
        count = sizes[-1]
        # §4.13 drops by name. The excess must cover a slot regardless of stack order.
        if count > excess[name]:
            partial_only.add(name)
        elif len(sizes) == 1 or count < sizes[0] + sizes[1]:
            narrow.append((count, name))
    return len(stacks) - len(partial_only), narrow, partial_only


def _free_slot_for_furnace(
    ex: Executor, state: State, target_item: str, scope: tuple, protected: Collection[str],
) -> Generator[dict, None, bool]:
    world_scope, _, _, epoch = scope
    state.refresh_status(ex.client, max_age_s=0)
    state.refresh_inventory(ex.client)  # Reuse the inventory snapshot from the rejected take when still clean.
    if state.inventory_dirty or _output_take_scope(ex, state) != scope:
        return False
    excluded = {target_item, *protected}
    stop_on = ("hurt", "death")
    aimed = False
    for aggressive in (False, True):
        while True:
            clearable, candidates, partial_only = _slot_clearing_drops(state, excluded, aggressive=aggressive)
            pickup_risk = pickup_backoff_remaining(state) > 0
            target_slots = 2 if pickup_risk or clearable > 1 else 1
            if (empty_slot_count(state) or 0) >= target_slots:
                return True
            if aggressive or target_slots == 2 or not candidates:
                break
            if not aimed:
                aimed = True
                if (yield from aim_open_throw_direction(ex, state, scope=world_scope, epoch=epoch)):
                    card_hit("C-1052", "熔炉窄清槽先转向开阔处抛投")
                    refresh_inventory(ex, state)
                    if state.inventory_dirty or _output_take_scope(ex, state) != scope:
                        return False
                    continue  # A pickup during the turn may change the best drop or the slot target.
            count, name = min(candidates)
            before = state.count(name)
            receipt = drop_with_pickup_tracking(ex, state, name, count, stop_on=stop_on)
            yield rec("drop", receipt, item=name, count=count)
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan("熔炉就地清槽动作被中断")
            state.refresh_inventory(ex.client)
            return (not state.inventory_dirty and _output_take_scope(ex, state) == scope
                    and before - state.count(name) == count)
        if not clearable:
            continue
        if aggressive:
            card_hit("C-926", f"熔炉常规清包未腾足空槽，按紧急配额为 {target_item} 清槽")
        if target_slots == 2:
            card_hit("C-1052", f"熔炉为领取 {target_item} 尝试预留两格，应对地面掉落抢槽")
        yield from drop_junk_in_place(ex, state, target_slots=target_slots, protected=excluded | partial_only,
                                      aggressive=aggressive, allow_recent_pickup=pickup_risk, stop_on=stop_on)
        if state.inventory_dirty or _output_take_scope(ex, state) != scope:
            return False
        slots = empty_slot_count(state) or 0
        if slots:
            if not aggressive:
                card_hit("C-801", f"熔炉白名单清出空槽供领取 {target_item}")
            if slots >= target_slots or not pickup_risk:
                return True
    return (empty_slot_count(state) or 0) > 0


def _is_inventory_full(exc: Replan) -> bool:
    code, _ = failure(exc)  # Already follows explicit __cause__ links through windows._take.
    if code == "inventory_full":
        return True
    if code == "replan" and "inventory_full" in str(exc):
        card_hit("C-735", "无结构化错误码，按 Replan 消息识别熔炉满包")
        return True
    return False


def _take_with_space(
    ex: Executor, state: State, target: dict, view: dict, section: str, item: str, count: int, *,
    failure_message: str | None = None, allow_partial_on_full: bool = False,
    check_safety: Callable[[], None] | None = None, protected: Collection[str] = (),
    on_recovered: Callable[[], None] | None = None,
) -> Generator[dict, None, tuple[dict, int, bool]]:
    if check_safety is not None:
        check_safety()
    scope = _output_take_scope(ex, state)
    try:
        return (yield from _take(ex, state, target, section, item, count,
                                 failure_message=failure_message, allow_partial_on_full=allow_partial_on_full))
    except Replan as exc:
        if scope is None or _output_take_scope(ex, state) != scope or not _is_inventory_full(exc):
            raise
        # The rejection may not carry window reconciliation metadata. Yield
        # before a drop even when the failed take did not produce a step record.
        yield rec("furnace_take_blocked", target=target, item=item, error_code="inventory_full")
        if check_safety is not None:
            check_safety()
        if not (yield from _free_slot_for_furnace(ex, state, item, scope, protected)):
            raise
        if not _furnace_has_room(state, view, section, item, count):
            raise
        if check_safety is not None:
            check_safety()
        if _output_take_scope(ex, state) != scope:
            raise
        try:
            result = yield from _take(ex, state, target, section, item, count,
                                      failure_message=failure_message, allow_partial_on_full=allow_partial_on_full)
        except Replan as retry:
            if _output_take_scope(ex, state) != scope or not _is_inventory_full(retry):
                raise
        else:
            card_hit("C-563", f"熔炉满包就地清槽后取回 {section} 的 {result[1]} 个 {item}")
            if on_recovered is not None:
                on_recovered()
            return result
        raise


def inspect_furnace(ex: Executor, target: dict) -> Generator[dict, None, dict]:
    """Use a reachable, observed furnace target and return its current window."""
    view = yield from window_view(ex, target)
    if bare(view.get("window")) != "furnace":
        raise Replan("目标窗口未确认是普通熔炉")
    return view


def load_furnace(
    ex: Executor, state: State, target: dict, *, raw_item: str | None = None,
    raw_count: int = 0, fuel_item: str, fuel_count: int,
    view: dict | None = None, replace_fuel: bool = False, output_item: str | None = None,
    check_safety: Callable[[], None] | None = None,
) -> Generator[dict, None, list[dict]]:
    """Load a new batch or refuel an observed batch. Inventory is checked per operation."""
    _positive_count(fuel_count)
    if raw_item is not None:
        _positive_count(raw_count)
    elif raw_count != 0:
        raise Replan("炉批原料数量缺少对应的原料物品")
    if view is None:
        if check_safety is not None:
            check_safety()
        view = yield from inspect_furnace(ex, target)
    pos = target.get("pos")
    if raw_item is not None and window_section(view, "input"):
        raise Replan(f"观察熔炉 {pos} input 仍有原料，先处理已有冶炼任务后重规划")
    fuel_slot = window_section(view, "fuel")
    if fuel_slot and not replace_fuel:
        raise Replan(f"观察熔炉 {pos} fuel 槽仍被占用，请先确认燃料")
    inputs = [("fuel", bare(fuel_item), fuel_count)]
    if raw_item is not None:
        inputs.insert(0, ("input", bare(raw_item), raw_count))
    state.refresh_inventory(ex.client)
    required: dict[str, int] = {}
    for _, item, count in inputs:
        required[item] = required.get(item, 0) + count
    for item, count in required.items():
        if state.count(item) < count:
            raise Replan(f"熔炉投放需 {count} 个 {item}，请补足材料")
    receipts = []
    output = window_section(view, "output")
    if output_item is not None and any(bare(slot.get("name")) != bare(output_item) for slot in output):
        old_item, old_count = bare(output[0].get("name")), output[0].get("count")
        if len(output) != 1 or not old_item:
            raise Replan(f"熔炉 {pos} output 槽观测不明确，停止装料")
        _positive_count(old_count)
        # §4.9: the server checks stack capacity and leaves the entire output if it won't fit.
        if check_safety is not None:
            check_safety()
        receipt, _, _ = yield from _take(ex, state, target, "output", old_item, old_count)
        receipts.append(receipt)
        if check_safety is not None:
            check_safety()
        view = yield from window_view(ex, target)
        if window_section(view, "output"):
            raise Replan(f"熔炉 {pos} output 仍有产物，停止装料")
        if raw_item is not None and window_section(view, "input"):
            raise Replan(f"观察熔炉 {pos} input 仍有原料，先处理已有冶炼任务后重规划")
        fuel_slot = window_section(view, "fuel")
        if fuel_slot and not replace_fuel:
            raise Replan(f"观察熔炉 {pos} fuel 槽仍被占用，请先确认燃料")
    if fuel_slot:
        witness = fuel_slot[0]
        old_item, old_count = bare(witness.get("name")), witness.get("count")
        if len(fuel_slot) != 1 or not old_item or type(old_count) is not int or old_count < 1:
            raise Replan(f"熔炉 {pos} fuel 槽观测不明确，停止换料")
        missing = f"熔炉 {pos} 换燃料时未确认收到 {old_count} 个 {old_item}"
        try:
            take_receipt, gained, inv_full = yield from _take_with_space(
                ex, state, target, view, "fuel", old_item, old_count,
                failure_message=missing, allow_partial_on_full=True,
                check_safety=check_safety, protected=required,
            )
        except Replan as exc:
            if _is_inventory_full(exc):
                state.refresh_inventory(ex.client)
                raise Replan(f"背包已满（inventory_full），熔炉 {pos} 换燃料无法取出 {old_item}；物品留在燃料槽") from exc
            raise
        receipts.append(take_receipt)
        if gained < old_count and inv_full:
            raise Replan(f"背包已满（inventory_full），熔炉 {pos} 换燃料仅部分取出 {old_item}，燃料槽仍有余量")
    for to, item, count in inputs:
        if check_safety is not None:
            check_safety()
        receipts.append((yield from _put(ex, state, target, {
            "op": "put", "item": item, "count": count, "to": to,
        })))
    return receipts


def collect_furnace(
    ex: Executor, state: State, target: dict, *, item: str, count: int | None = None,
    section: str = "output", view: dict | None = None, inspect_after: bool = True,
    require_empty: bool = False,
) -> Generator[dict, None, dict]:
    """Collect witnessed output or a returned fuel-slot item and verify its bag delta."""
    if section not in ("output", "fuel"):
        raise Replan("熔炉领取仅支持 output 或 fuel 槽位")
    if view is None:
        view = yield from inspect_furnace(ex, target)
    available = window_amount(view, section, item)
    amount = available if count is None else count
    _positive_count(amount)
    if available < amount:
        raise Replan(f"熔炉 {section} 槽未观察到足够的 {item}")
    pos = target.get("pos")
    message = (f"熔炉 {pos} take output 后背包铁锭未确认增加 {amount} 个"
               if item == "iron_ingot" and section == "output" else None)
    # §4.9：output 成品区只能整组取，放不下报 inventory_full；fuel 在不要求清空时允许部分取出。
    allow_partial = section == "fuel" and not require_empty
    receipt, gained, inv_full = yield from _take_with_space(
        ex, state, target, view, section, bare(item), amount,
        failure_message=message, allow_partial_on_full=allow_partial,
    )
    after = None
    if inspect_after or require_empty:
        after = yield from inspect_furnace(ex, target)
        if require_empty and window_section(after, section):
            raise Replan(f"熔炉 {pos} 取出后 {section} 仍有剩余产物：{after}")
    return {
        "receipt": receipt,
        "view": after,
        "count": min(gained, amount) if inv_full else amount,
        "inventory_full": inv_full,
    }


def _blocks_shaft(state: State, dimension: str, cell: Cell, *, capped: bool) -> bool:
    from .mine_shaft import shaft_waypoints
    from .world_memo import memo_for

    shaft = memo_for(state).get_mine_shaft(dimension=dimension)
    if shaft is None:
        return False
    entry, low = block_cell(shaft["entry"]), block_cell(shaft["lowest_pos"])
    x, y, z = cell
    for sx, sy, sz in (*shaft_waypoints(state, shaft, target_y=low[1]), entry, low):
        lateral = abs(sx - x) + abs(sz - z)
        if lateral == 0 and sy - 1 <= y <= sy + 1:
            return True  # Footing or closure.
        if capped and lateral == 1 and sy <= y <= sy + 1:
            return True  # Preserve the side wall of a capped stairway.
    return False


def furnace_slots_empty(view: dict) -> bool:
    """Only a complete, non-interrupted observation proves that all three slots are empty."""
    return (not view.get("interrupted_by") and not view.get("dimension_changed")
            and isinstance(sections := view.get("sections"), dict)
            and all(sections.get(slot) == [] for slot in ("input", "fuel", "output")))


def reclaim_empty_furnace(
    ex: Executor, state: State, kind: str, pos: Sequence[int], *,
    scope: tuple[str, int, int], view: dict | None = None, newly_placed: bool = False,
    require_extinguished: bool = False,
) -> Generator[dict, None, bool]:
    """Supply furnace window and shaft-safety evidence to the shared reclaim primitive."""
    # The lease book and navigation modules also use the furnace helpers.
    from .field import _support_cells
    from .mining import CARDINALS, matches_fluid
    from .workstations import reclaim_field_station

    dim, cell, epoch = scope[0], block_cell(pos), ex._preempt_epoch

    def still_safe() -> bool:
        intent = state.safety_intent or {}
        return (state.world_scope() == scope and ex._preempt_epoch == epoch
                and not state.in_safe_mode and not state.get_recent_hurt()
                and not (intent.get("severity") == "urgent" and time.monotonic() < intent.get("expires_at", inf)))

    def safe_stance(st: dict) -> bool:
        return (bool(st.get("pos")) and st.get("ready") is not False
                and _dry_grounded(st) and not st.get("on_fire") and cell not in _support_cells(st["pos"]))

    def before_dig() -> Generator[dict, None, bool]:
        observed = view
        if observed is None:
            st = state.refresh_status(ex.client, max_age_s=0)
            if not still_safe() or not safe_stance(st) or not can_reach_block(
                ex, st, cell, reach=STATION_EYE_REACH, reject_waterlogged=True,
            ):
                return False
            observed = yield from window_view(ex, {"pos": list(cell)}, retries=0)
        if (bare(observed.get("window")) != kind
                or (require_extinguished and (observed.get("info") or {}).get("burning") is not False)
                or not furnace_slots_empty(observed)):
            return False

        st = state.refresh_status(ex.client, max_age_s=0)
        if not still_safe() or not safe_stance(st):
            return False
        x, y, z = cell
        above = (x, y + 1, z)
        neighbors = (cell, above, (x, y - 1, z), *((x + dx, y, z + dz) for dx, dz in CARDINALS))
        nearby = get_cached_blocks(ex, neighbors, dimension=dim, force=True)
        head = bare(nearby.get(above, {}).get("name"))
        if (bare(nearby.get(cell, {}).get("name")) != kind
                or any(bare(nearby.get(p, {}).get("name")) in ("", "unknown", "void_air")
                       or matches_fluid(nearby[p]) for p in neighbors)
                or _is_falling_block(head) or _blocks_shaft(state, dim, cell, capped=head not in AIR)
                or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH, reject_waterlogged=True, cache=nearby)):
            return False
        state.drain(ex.client)
        return still_safe() and state.pos == st["pos"]

    if not still_safe():
        return False
    return (yield from reclaim_field_station(
        ex, state, kind, cell, dimension=dim, newly_placed=newly_placed, before_dig=before_dig,
        allow_registered_field=True, min_picks=STONE_OR_BETTER_PICKS, exact_remove=True, skip_equip=True, dig_retries=0,
    ))
