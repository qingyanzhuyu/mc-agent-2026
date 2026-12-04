"""Place and use the reserved bed pair, never reclaim it as a portable bed."""
from ..cardhit import card_hit
from ..runtime import Replan
from .base import rec
from .home_room import _guard, ensure_home_fixture, enter_home, seal_home
from .items import bare
from .observations import observe_block
from .recipes import crafting_table_unavailable
from .sightline import STATION_EYE_REACH, can_reach_block
from .world_memo import memo_for


def home_bed_ready(state, room):
    from .survival_camp import _held_bed, _wool_bed, bed_planks_available

    camp = memo_for(state).get_camp() or {}
    return (camp.get('bed') == list(room.bed_foot) or _held_bed(state) is not None
            or (_wool_bed(state) is not None and bed_planks_available(state) >= 3))


def use_home_bed(ex, state, room, *, sleep, already_achieved=False):
    from .spawn_bed import _owned_pair
    from .survival_camp import (
        _BEDS, _bed_observed, _bed_placement, _can_sleep_now, _click_bed, _craft_bed,
        _craft_planks_from_log, _held_bed, _place_bed, _plank_plan, _since_seq,
        _sleep_confirmed, _sleep_window, _wool_bed,
    )

    check = _guard(ex, state)
    st = yield from enter_home(ex, state, room)
    if sleep:
        _sleep_window(st, state)
    memo = memo_for(state)
    foot, head = room.bed_foot, room.bed_head
    bed = bare(observe_block(ex, foot, force=True).get('name'))
    if bed not in _BEDS:
        state.refresh_inventory(ex.client)
        bed = _held_bed(state)
        if bed is None:
            bed = _wool_bed(state)
            if bed is None:
                raise Replan('室内据点缺床或三块同色羊毛')
            table = yield from ensure_home_fixture(ex, state, room, 'crafting_table', reserve_planks=3)
            if table is None:
                raise crafting_table_unavailable()
            if not _plank_plan(state, 3):
                yield from _craft_planks_from_log(ex, state)
            yield from _craft_bed(ex, state, bed, table, shelter_only=False, check_request=check)
        _bed_placement(ex, check(), pair=(foot, head), air_only=True)
        yield from _place_bed(ex, state, bed, foot, head, check_site=lambda st, *_: check(st))
        card_hit('C-1241', '在整平的小屋预留格放下永久床')
    if not _owned_pair(ex, foot, head, bed) or not _bed_observed(ex, foot, bed, head):
        raise Replan('室内床两格朝向、净空、承重或空闲状态未确认')
    memo.set_camp(room.entry, bed=foot)
    if sleep or _can_sleep_now(check()) is True:
        yield from seal_home(ex, state, room)
    st = check()
    if sleep:
        _sleep_window(st, state)
    if not can_reach_block(ex, st, foot, reach=STATION_EYE_REACH):
        raise Replan('室内床失去交互视线')
    since = _since_seq(ex, state) if sleep else None
    evidence = yield from _click_bed(ex, state, foot)
    receipt, after = evidence['receipt'], evidence['after']['status']
    if (bare(after.get('dimension')) != 'overworld' or after.get('alive') is not True
            or after.get('ready') is not True or receipt.get('obstructed')):
        raise Replan('室内点床后未确认主世界安全状态或存在床位阻挡')
    if sleep:
        verified = _sleep_confirmed(ex, evidence, since, already_achieved=already_achieved)
    elif not (receipt.get('slept') is True or (_can_sleep_now(st) is False
              and receipt.get('interacted') is not False and receipt.get('daytime') is True)):
        raise Replan('室内点床未确认设置重生点')
    memo.set_respawn_bed(head, foot, bed)
    card_hit('C-1241', '确认室内床重生点' + ('与入睡' if sleep else ''))
    if sleep:
        yield rec('verify_sleep', verified)
