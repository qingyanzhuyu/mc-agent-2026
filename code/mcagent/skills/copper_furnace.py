"""Copper furnace transactions and iron-first handoff (API §4.9)."""
from __future__ import annotations

import math
import time

from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .field import settle_local_status
from .furnace_lease import (
    EXTENDED_FUEL_BURNS, IRON_LEASE_RADIUS, RAW_LOG_FUELS, checked_smelting_station, collect_leased, lease_book_for,
)
from .iron_gear import copper_ingot_demand, copper_work_safe, has_outgrown_copper
from .items import bare
from .sightline import STATION_EYE_REACH, TEMP_STATION_REACH, can_reach_block
from .windows import _put, _take, apply_window_ops, window_amount, window_section, window_view
from .world_memo import memo_for

COPPER_BATCH = "smelt_copper"
COPPER_LEASE_RADIUS = 16
_MAX_INDEPENDENT_BATCH = 8
_FUEL_SLOT_LIMIT = 64
_WINDOW_ERRORS = ("not_loaded", "out_of_reach", "no_window", "window_timeout", "section_full", "inventory_full")
_UNSAFE_LANDING_FLAGS = ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle")


def _interrupted(receipt):
    return receipt.get("interrupted_by") or receipt.get("dimension_changed")


def _recoverable(err, codes):
    code, extra = failure(err)
    return (code in codes and "抢占" not in str(err) and not _interrupted(extra)
            and extra.get("cause") not in ("hurt", "death", "server_changed"))


def _check_receipt(receipt):
    if _interrupted(receipt):
        raise Replan("铜炉操作被中断或切换维度")


def _iron_pending(state, dimension, pos, *, mark_ignored=False):
    if any(state.count(item) for item in ("raw_iron", "raw_iron_block", "iron_ore", "deepslate_iron_ore")):
        return True
    book = lease_book_for(state)
    ignored = False
    for lease in book.active_leases(dimension=dimension):
        if lease.expected_output != "iron_ingot":
            continue
        if math.dist(pos, lease.pos) <= IRON_LEASE_RADIUS and not (
            book.iron_window_deferred(lease) or book.iron_pickup_deferred(lease)
        ):
            return True
        ignored = True
    if mark_ignored and ignored:
        card_hit("C-048", "远处或退避中的旧铁炉不阻塞本地铜批")
    return False


def _outgrown_copper_blocks(state, target_ingots):
    return not target_ingots and has_outgrown_copper(state)


def _copper_deficit(state, target_ingots=0):
    if target_ingots > 0 and state.count("spyglass"):
        return 0
    return max(0, (target_ingots or copper_ingot_demand(state)) - state.count("copper_ingot"))


def _load_deficit(state, source, target_ingots=0):
    deficit = _copper_deficit(state, target_ingots)
    if not deficit and state.count("raw_copper"):
        card_hit("C-048", f"{source}：铜锭需求已满足，不再装炉")
    return deficit


def _fuel_reserve(fuel):
    if fuel in RAW_LOG_FUELS or fuel.endswith("_planks"):
        return 4
    return 2 if fuel == "stick" else 0


def _fuel_plan(state, wanted, reserved):
    best = (0, None, 0)
    if wanted <= 0:
        return best
    for fuel, burn in EXTENDED_FUEL_BURNS.items():
        if fuel == "lava_bucket":
            continue
        available = state.count(fuel) - reserved.get(fuel, 0) - _fuel_reserve(fuel)
        if available <= 0:
            continue
        covered = min(wanted, math.floor(min(available, _FUEL_SLOT_LIMIT) * burn))
        if covered > best[0] or (covered == best[0] > 0 and fuel in ("coal", "charcoal")):
            best = (covered, fuel, math.ceil(covered / burn))
    return best


def burn_capacity(view, active_fuel):
    """Credit only a known live fuel; leave one item's burn time for round trips."""
    info = view.get("info") or {}
    left = info.get("fuel_left")
    if active_fuel and info.get("burning") and type(left) in (int, float) and 0 < left <= 1:
        return max(0, math.floor(EXTENDED_FUEL_BURNS.get(active_fuel, 0) * left - 1))
    return 0


def known_burn_fuel(view, active, queued):
    if not (view.get("info") or {}).get("burning"):
        return queued
    return active if queued is None or active == queued else None


def _reachable(ex, st, pos, *, temporary=False):
    if not temporary:
        return can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)
    from .workstations import TEMP_STATION_PASSABLE

    return can_reach_block(ex, st, pos, reach=TEMP_STATION_REACH, passable=TEMP_STATION_PASSABLE,
                           reject_waterlogged=True)


def _require_current_stance(ex, state, st, scope, epoch):
    intent = state.safety_intent or {}
    urgent = intent.get("severity") == "urgent" and time.monotonic() < intent.get("expires_at", math.inf)
    if (state.world_scope() != scope or ex._preempt_epoch != epoch or urgent
            or st.get("ready") is False or st.get("alive") is False or not st.get("pos")):
        raise Replan("铜炉操作被抢占、角色未就绪或世界状态变化")


def _fresh_stance(ex, state, scope, epoch, *, settle=False):
    st = state.refresh_status(ex.client, max_age_s=0)
    _require_current_stance(ex, state, st, scope, epoch)
    if (settle and st.get("on_ground") is False
            and not any(st.get(flag) for flag in _UNSAFE_LANDING_FLAGS)):
        st = settle_local_status(ex, state)
        _require_current_stance(ex, state, st, scope, epoch)
        if st.get("on_ground") is True and not any(st.get(flag) for flag in _UNSAFE_LANDING_FLAGS):
            card_hit("C-555", "铜炉作业短等干地落稳后继续复核")
    return st


def _can_work(ex, state, st, dim):
    return copper_work_safe(state, st, client=ex.client) and not _iron_pending(state, dim, st["pos"])


def nearby_copper_lease(state, dim, cell):
    return any(lease.consumer == COPPER_BATCH and math.dist(cell, lease.pos) <= COPPER_LEASE_RADIUS
               for lease in lease_book_for(state).active_leases(dimension=dim))


def _can_load(ex, state, st, pos, dim, *, target_ingots=0, temporary=False):
    if (_outgrown_copper_blocks(state, target_ingots) or not _can_work(ex, state, st, dim)
            or not _reachable(ex, st, pos, temporary=temporary)
            or lease_book_for(state).get_lease(pos, dimension=dim) is not None):
        return False
    if nearby_copper_lease(state, dim, pos):
        card_hit("C-602", "目标炉附近已有活跃铜炉租约，不再装第二炉")
        return False
    return True


def _inspect(ex, state, pos, kind, dim):
    with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=kind):
        view = yield from window_view(ex, {"pos": list(pos)}, retries=0)
    _check_receipt(view)
    if bare(view.get("window")) not in (kind, "furnace"):
        raise Replan(f"窗口未确认是 {kind}，不进行铜炉操作")
    return view


def _load(ex, state, pos, kind, view, *, scope, epoch, minimum, source, burn_fuel=None, iron_handoff=False,
          target_ingots=0, check_setup=None):
    from ..loop.reserve import reserved_item_counts

    dim = scope[0]
    st = _fresh_stance(ex, state, scope, epoch, settle=True) if check_setup is None else check_setup()
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if (state.inventory_dirty or not _can_load(ex, state, st, pos, dim, target_ingots=target_ingots,
                                               temporary=check_setup is not None)
            or window_section(view, "input") or window_section(view, "output")):
        return None
    if not (deficit := _load_deficit(state, source, target_ingots)):
        return None
    # The independent skill already holds its own material reservation.
    reserved = reserved_item_counts(state) if iron_handoff else {}
    raw = min(deficit, state.count("raw_copper") - reserved.get("raw_copper", 0))
    if not iron_handoff and raw > _MAX_INDEPENDENT_BATCH:
        raw = _MAX_INDEPENDENT_BATCH
        card_hit("C-048", "独立铜批最多装 8 粗铜，缩短占炉时间")
    residual = burn_capacity(view, burn_fuel)
    queued = window_section(view, "fuel")
    if queued:
        queued_fuel = bare(queued[0].get("name"))
        if len(queued) != 1 or queued_fuel == "lava_bucket" or queued_fuel not in EXTENDED_FUEL_BURNS:
            return None  # Leave other skills' fuel and returned buckets alone.
        covered = math.floor(window_amount(view, "fuel", queued_fuel) * EXTENDED_FUEL_BURNS[queued_fuel])
        fuel, qty = None, 0
    else:
        covered, fuel, qty = _fuel_plan(state, raw - residual, reserved)
        queued_fuel = fuel
    count = min(raw, residual + covered)
    if count < min(minimum, deficit):
        return None
    target = {"pos": list(pos)}
    if fuel is not None:
        if _fuel_reserve(fuel) == 4:
            card_hit("C-048", f"投放 {qty} {fuel}，至少保留 4 份木料")
        with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=kind):
            receipt = yield from _put(ex, state, target, {"op": "put", "item": fuel, "count": qty, "to": "fuel"})
        _check_receipt(receipt)
        st = _fresh_stance(ex, state, scope, epoch) if check_setup is None else check_setup()
        if state.inventory_dirty or not _can_load(ex, state, st, pos, dim, target_ingots=target_ingots,
                                                   temporary=check_setup is not None):
            return None
        if not (deficit := _load_deficit(state, source, target_ingots)):
            return None
        count = min(count, deficit)
        if count < min(minimum, deficit):
            return None
    before = state.count("raw_copper")
    if state.inventory_dirty or before - reserved.get("raw_copper", 0) < count:
        return None
    if _iron_pending(state, dim, st["pos"], mark_ignored=True):
        return None
    book = lease_book_for(state)
    with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=kind):
        receipt = ex.window_act(target, [{"op": "put", "item": "raw_copper", "count": count, "to": "input"}])
        state.refresh_inventory(ex.client)
        lease = None
        if (not state.inventory_dirty and before - state.count("raw_copper") >= count
                and state.world_scope() == scope and not receipt.get("dimension_changed")
                and receipt.get("interrupted_by") != "death"):
            # Record the committed deposit before yielding to Safety.
            lease = book.register_lease(
                pos, dimension=dim, station_kind=kind, input_item="raw_copper", count=count, consumer=COPPER_BATCH,
                burn_fuel=known_burn_fuel(view, burn_fuel, queued_fuel),
            )
            if check_setup is None:
                memo_for(state).record_station(kind, pos, dimension=dim)
            mode = "临时炉" if check_setup is not None else "异步"
            card_hit("C-048", f"{source}：{mode}装炉 {count} 粗铜")
            if target_ingots:
                card_hit("C-670", f"望远镜定向投炉 {count} 粗铜，不受铜器阶段停炉限制")
        yield rec("window_act", receipt, target=target, reason=source)
        _check_receipt(receipt)
        if lease is None:
            raise Replan("铜炉装料后背包粗铜未确认扣除")
    return lease


def reuse_iron_furnace_for_copper(ex, state, pos, kind, *, dimension, view=None, burn_fuel=None):
    """After the final iron pickup only; no travel or wait for copper output."""
    state.refresh_inventory(ex.client)
    if state.inventory_dirty or not state.count("raw_copper"):
        return None
    scope, epoch = state.world_scope(), ex._preempt_epoch
    st = _fresh_stance(ex, state, scope, epoch)
    source = "铁料清空后复用同炉"
    if has_outgrown_copper(state):
        card_hit("C-473", "已有铁镐或铁甲，收铁后不再转装铜炉")
        return None
    if (scope[0] != bare(dimension) or not _can_load(ex, state, st, pos, scope[0])
            or not _load_deficit(state, source)):
        return None
    try:
        if view is None:
            view = yield from _inspect(ex, state, pos, kind, scope[0])
        return (yield from _load(ex, state, pos, kind, view, scope=scope, epoch=epoch, minimum=1,
                                 burn_fuel=burn_fuel, source=source, iron_handoff=True))
    except Replan as err:
        if not _recoverable(err, _WINDOW_ERRORS):
            raise
        return None


def give_iron_priority(ex, state, pos, kind, view, lease):
    """Empty copper input/output for iron without waiting for the batch to finish."""
    book = lease_book_for(state)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    dim = scope[0]
    _check_receipt(view)
    target = {"pos": list(pos)}

    def require_station(expected_lease):
        st = _fresh_stance(ex, state, scope, epoch)
        if book.get_lease(pos, dimension=dim) is not expected_lease or not _reachable(ex, st, pos):
            raise Replan("铜炉租约或可达性已变化，不能接管装铁")

    require_station(lease)
    if window_amount(view, "input", "raw_copper"):
        # Input may shrink while the furnace works; take the live stack, not the old count.
        with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=kind):
            receipt = yield from apply_window_ops(ex, state, target, [{"op": "take", "from": "input", "item": "raw_copper"}])
        _check_receipt(receipt)
        require_station(lease)
        view = yield from _inspect(ex, state, pos, kind, dim)
    require_station(lease)
    if window_section(view, "input"):
        raise Replan("铜炉原料槽尚未腾空，不能装铁")
    output = window_amount(view, "output", "copper_ingot")
    if lease is not None:
        yield from collect_leased(ex, state, lease, view=view, check_safety=lambda: require_station(lease))
    elif output:
        with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=kind):
            receipt, _, _ = yield from _take(ex, state, target, "output", "copper_ingot", output)
        _check_receipt(receipt)
    require_station(None)
    if output:
        view = yield from _inspect(ex, state, pos, kind, dim)
        require_station(None)
    if window_section(view, "input") or window_section(view, "output"):
        raise Replan("未确认铜批已完全腾出工作站")
    card_hit("C-048", "铁料接管铜炉，先收回铜批")
    return view
