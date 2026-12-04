"""Collect descent water from the current dry stance, without a supply detour."""
from __future__ import annotations

from contextlib import closing

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .brake_remedies import place_own_station, reclaim_own_station
from .field import scan_blocks
from .items import AIR, bare
from .mine_return import has_open_mine_ceiling, is_in_known_mine
from .mining import SOLID_SUPPORT, dry_footing
from .night_shelter import safe_for_night_work, shelter_at_stance
from .observations import completed_advancements, refresh_inventory
from .recipes import RECIPES, _table_position, craft_recipe, craft_window_backoff_reason
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block
from .surface_return import confirmed_surface
from .water_source import WATER_TYPES, remember_scoop, verified_water_source
from .world_memo import memo_for, nearest_water_source

_MILESTONES = {"story/lava_bucket", "story/form_obsidian"}
_STOP = ("hurt", "death")
_BUCKET_INGOTS = RECIPES["bucket"].ingredients[0][1]


def _safe_stance(state, st):
    return (bare(st.get("dimension")) == "overworld" and st.get("pos")
            and st.get("ready") is True and st.get("alive") is not False
            and st.get("on_ground") is True and not st.get("dimension_changing")
            and not st.get("is_sleeping") and not state.safety_intent
            and not state.get_active_escape() and state.get_in_wall() is None
            and not state.has_contact_fire(st) and not state.get_support().get("risk")
            and shelter_at_stance(state, st) is None
            and safe_for_night_work(state, st, clear_dist=8.0))


def _at_descent_entry(ex, state, pos, cell):
    if confirmed_surface(state) == cell:
        return True
    if shaft := memo_for(state).get_mine_shaft(dimension="overworld"):
        x, y, z = shaft["entry"]
        if abs(cell[1] - y) <= 2 and max(abs(cell[0] - x), abs(cell[2] - z)) <= 4:
            return True
    return not is_in_known_mine(state, pos, recorded_only=True) and has_open_mine_ceiling(ex, pos)


def _source_at(ex, state, st, pos):
    if can_reach_block(ex, st, pos, reach=STATION_EYE_REACH,
                       passable=AIR - {"void_air"}, reject_waterlogged=True):
        return verified_water_source(ex, state, pos, "overworld")
    return None


def _local_miss(exc, codes):
    code, detail = failure(exc)
    return (code in codes and "抢占" not in str(exc) and not any(
        detail.get(key) for key in ("cause", "interrupted_by", "dimension_changed")
    ))


def _check_receipt(receipt):
    if receipt and (receipt.get("interrupted_by") or receipt.get("dimension_changed")):
        raise Replan("下矿备水动作被安全层或世界变更中断")


def _try_extra_bucket(ex, state, source, check):
    from ..loop.reserve import reservation_book_for

    if craft_window_backoff_reason(state, "bucket"):
        return
    if (book := reservation_book_for(state)) is not None and not book.can_reserve_plan(
        state, "mine_water", (("iron_ingot", _BUCKET_INGOTS, "consume"),),
        craft_item="bucket",
    ):
        return
    portable = False
    try:
        table = yield from _table_position(ex, state, local_only=True)
    except EnvBlocked as exc:
        if exc.missing_predicate != "station_ready:crafting_table":
            raise
        if not state.count("crafting_table"):
            return
        check()
        table = yield from place_own_station(ex, state, "crafting_table", allow_craft=False)
        if table is None:
            return
        portable = True

    # A station is only worth using while there is still water to collect from here.
    if _source_at(ex, state, check(), source):
        try:
            with closing(craft_recipe(ex, state, "bucket", goal_qty=2, table_pos=table,
                                      empty_retries=0, allow_slot_clear=False, check_request=check)) as craft:
                for step in craft:
                    yield step
                    _check_receipt(step["result"])
        except EnvBlocked as exc:
            if exc.missing_predicate != "station_ready:crafting_table":
                raise
        except Replan as exc:
            if not _local_miss(exc, ("no_window", "inventory_full")):
                raise
    if portable:
        check()
        yield from reclaim_own_station(ex, state, "crafting_table", table)


def prepare_mine_water(ex, state, status):
    """Yield optional local supply actions at an actual descent, given fresh status.

    Does not walk for either water or a table. A supply miss leaves mining free
    to continue; an interruption or newly unsafe stance is not a supply miss.
    """
    if not _safe_stance(state, status):
        return
    if state.inventory_dirty:
        refresh_inventory(ex, state)
    if not state.count("bucket") or state.count("water_bucket"):
        return

    stance = block_cell(status["pos"])
    scope, connection, epoch, hurt = state.world_scope(), state.connection_epoch, ex._preempt_epoch, state.last_hurt_at

    def check():
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or state.connection_epoch != connection or ex._preempt_epoch != epoch
                or state.last_hurt_at != hurt or not _safe_stance(state, st)
                or block_cell(st["pos"]) != stance):
            raise Replan("下矿备水期间站位或安全状态变化")
        return st

    if not _at_descent_entry(ex, state, status["pos"], stance):
        return
    if _MILESTONES <= completed_advancements(ex):
        return
    memo = memo_for(state)
    lead = nearest_water_source(memo, status, "overworld", stance[1], max_dist=STATION_EYE_REACH)
    source = None
    if lead is not None and _source_at(ex, state, check(), lead.pos):
        source = lead.pos
        card_hit("C-1193", "下矿入口复用眼距内的已登记自然水源")
    if source is None:
        scan = scan_blocks(ex, state, WATER_TYPES, radius=5, limit=12, verify=False)
        st = check()
        if (not scan["ready"] or bare(scan["dimension"]) != "overworld" or not scan["origin"]
                or block_cell(scan["origin"]) != stance):
            return
        source = next((tuple(hit["pos"]) for hit in scan["blocks"]
                       if (bare(hit.get("name")) != "water"
                           or not memo.water_source_blocked(tuple(hit["pos"]), dimension="overworld"))
                       and _source_at(ex, state, st, hit["pos"])), None)
    if source is None or not dry_footing(ex, stance, SOLID_SUPPORT, surface=True):
        return

    inv = refresh_inventory(ex, state)
    if state.count("water_bucket"):
        return
    if (state.count("bucket") == 1 and state.count("iron_ingot") >= _BUCKET_INGOTS
            and inv.get("empty_slots") != 0):
        yield from _try_extra_bucket(ex, state, source, check)
        inv = refresh_inventory(ex, state)

    empty = state.count("bucket")
    st = check()
    if (not empty or state.count("water_bucket") or (empty > 1 and inv.get("empty_slots") == 0)
            or not (block := _source_at(ex, state, st, source))
            or not dry_footing(ex, stance, SOLID_SUPPORT, surface=True)):
        return
    try:
        receipt = ex.interact(pos=list(source), item="bucket", stop_on=_STOP, retries=0)
    except Replan as exc:
        if not _local_miss(exc, ("cannot_interact", "out_of_reach", "out_of_range", "inventory_full")):
            raise
        yield rec("interact", pos=list(source), item="bucket", error_code=failure(exc)[0])
        check()
        return
    yield rec("interact", receipt, pos=list(source), item="bucket")
    _check_receipt(receipt)
    check()
    refresh_inventory(ex, state)
    if state.count("water_bucket") == 1 and state.count("bucket") == empty - 1:
        remember_scoop(ex, state, source, block)
        card_hit("C-982", "下矿前装好一桶水")
