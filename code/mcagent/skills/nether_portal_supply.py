"""Bring verified lava buckets back to the existing portal construction stance."""
from __future__ import annotations

from contextlib import closing

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from . import nav_control
from .landmark_nav import _DEEP_VERTICAL_GAP, LandmarkRouteBlocked, walk_to_landmark_anchor
from .lava_mine_route import _join_path, walk_recorded_lava_route
from .lava_tunnel import lava_underground
from .mine_return import is_underground_in_mine
from .nav import NavRouteBlocked
from .nether_cast_access import approach_lava_pool
from .nether_mining import _harvest_obsidian, _take_available, _work_standing
from .nether_site import OBSIDIAN, _approach, _cell, _center, _dimension, _grounded_status, _pos, _walk
from .ore_ledger import _dry_edge
from .world_memo import memo_for


def supply_portal_obsidian(ex, state, *, needed):
    """Acquire loose obsidian up to the freshly verified held-total target."""
    card_hit("C-1582", f"按半成品缺额补黑曜石：只收集 {needed - state.count(OBSIDIAN)} 块")
    yield from _take_available(ex, state, OBSIDIAN, needed, "overworld")
    if state.count(OBSIDIAN) < needed:
        yield from _harvest_obsidian(ex, state, needed, "overworld")


def fetch_portal_lava(ex, state, home, health, *, needed):
    """Fill up to the needed number of empty buckets and return to the exact dry cell.

    Only use after the caller's local dry source search fails. A safe route miss
    blocks casting; damage, displacement during a checked step, and preemption
    instead replan. Filled buckets stay in inventory if the return is blocked.
    """
    from .nether_cast import _LIMIT, _collect_lava, _lava_routes

    home = tuple(home)
    scope, epoch, hurt_at = state.world_scope(), ex._preempt_epoch, state.last_hurt_at
    memo = memo_for(state)
    dim = "overworld"

    def check_context():
        nonlocal health
        if (scope[0] != dim or state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.safety_intent or state.get_active_escape() or state.last_hurt_at > hurt_at
                or state.hp < health):
            raise Replan("铸门运岩浆途中受伤、被避险抢占或世界状态变化")
        health = max(health, state.hp)

    def stop_on():
        check_context()
        return ("hurt", "death")

    def check_travel(status):
        check_context()
        if (_dimension(status) != dim or status.get("dimension_changing")
                or not _grounded_status(status) or status.get("health", 20) < health):
            raise Replan("站位不稳：铸门运岩浆途中未确认安全干燥落脚")

    def standing(expected=None):
        check_context()
        status = state.refresh_status(ex.client, max_age_s=0)
        check_travel(status)
        here = _cell(_pos(status))
        if (expected is not None and here != expected) or not _work_standing(ex, status, force=True):
            raise Replan("站位不稳：铸门运岩浆未确认指定的干燥承重站位")
        check_context()
        return status, here

    def checked(actions):
        # Keep subgenerators' return values and do not advance them after a
        # safety interruption, including on a movement receipt before status refresh.
        with closing(actions):
            while True:
                check_context()
                try:
                    action = next(actions)
                except StopIteration as done:
                    check_context()
                    return done.value
                yield action
                result = action.get("result") or {}
                reported_hp = result.get("health")
                if (result.get("interrupted_by") or result.get("dimension_changed")
                        or (type(reported_hp) in (int, float) and reported_hp < health)):
                    raise Replan("铸门运岩浆动作中受伤、被打断或切换维度")

    def below_surface(here):
        return here != entry and (lava_underground(state, ex) or is_underground_in_mine(ex, state))

    def return_miss():
        return EnvBlocked("站位不稳：未确认回到原铸门站位的干燥路线", missing_predicate="portal_lava_return",
                          searched_volume="近场干路、已登记矿道或原地表站位", wake_on="cell_or_inventory_changed")

    def local_return(here):
        if here == home:
            return True
        route = _approach(ex, here, home)
        if route is None:
            return False
        yield from checked(_walk(ex, state, route, dim))
        standing(home)
        return True

    def finish_mine_return(status, here):
        # The recorded route targets a useful tread beside the destination,
        # not necessarily the destination itself. Join only on witnessed steps.
        path = _join_path(ex, _pos(status), (home,), check_context)
        if path is None:
            raise return_miss()
        for step in path:
            origin = _pos(status) if here[1] == step[1] else _center(here)
            if _dry_edge(ex, origin, _center(step), {}, force=True, single_step=True) is None:
                raise return_miss()
            yield from checked(nav_control.control_step_to(
                ex, state, _center(step), max_steps=2, stop_on=stop_on,
            ))
            status, actual = standing()
            if actual == here:
                raise return_miss()
            if actual != step:
                raise Replan("铸门运岩浆复走矿道时偏离核验踏格")
            here = step

    def return_home():
        status, here = standing()
        if (yield from local_return(here)):
            return
        if home_buried:
            reached = yield from checked(walk_recorded_lava_route(ex, state, home, check_status=check_travel))
            status, here = standing()
            if (yield from local_return(here)):
                return
            if not reached:
                raise return_miss()
            yield from finish_mine_return(status, here)
        else:
            if below_surface(here):
                reached = yield from checked(walk_recorded_lava_route(ex, state, None, check_status=check_travel))
                status, here = standing()
                if (yield from local_return(here)):
                    return
                if not reached or here != entry:
                    raise return_miss()
            try:
                yield from checked(walk_to_landmark_anchor(
                    ex, state, status, home, label="portal_lava_return", rng=0, surface=True,
                    # Climb/descend on observed surface waypoints before aiming
                    # for home rather than sending the final leg across a cliff.
                    final_stands=lambda cur: [home] if abs(cur[1] - home[1]) < _DEEP_VERTICAL_GAP else [],
                    follow_surface_grade=True, cool_on_failure=False, check_status=check_travel,
                ))
            except (LandmarkRouteBlocked, NavRouteBlocked) as exc:
                standing()
                raise return_miss() from exc
        if standing()[1] != home:
            raise return_miss()

    def scoop(target):
        try:
            bank = yield from checked(approach_lava_pool(ex, state, home))
        except (LandmarkRouteBlocked, NavRouteBlocked) as exc:
            raise EnvBlocked("未找到可达的已登记岩浆池岸", missing_predicate="portal_lava_sources",
                             searched_volume="已登记岩浆池锚点和矿道", wake_on="chunk_moved") from exc
        standing(bank)
        reserved = set()
        rows = []
        filled = state.count("lava_bucket")
        while filled < target:
            if not rows:
                if len(reserved) == _LIMIT:
                    break
                wanted = min(target, filled + _LIMIT - len(reserved))
                rows = _lava_routes(ex, state, bank, wanted, reserved, require_all=False)
                if not rows:
                    break
                # Collection consumes rows through its first successful fill.
                # Reuse the remaining routes and never replan a selected source.
                reserved.update(source for source, _ in rows)
                rows = [row for row in rows if not memo.is_blocked(row[0], dimension=dim, category="lava_source")]
                if not rows:
                    continue
            standing(bank)
            yield from checked(_collect_lava(ex, state, bank, rows, health, required=False))
            standing(bank)
            filled = state.count("lava_bucket")
        if filled:
            return bank, filled
        raise EnvBlocked("挡流没确认：已登记池岸附近没有可安全往返的静止岩浆源",
                         missing_predicate="portal_lava_sources",
                         searched_volume=f"池岸附近最多 {_LIMIT} 个静止源格", wake_on="chunk_moved")

    standing(home)
    state.refresh_inventory(ex.client)
    target = min(needed, state.count("bucket"))
    if not state.count("water_bucket") or target <= 0 or state.count("lava_bucket"):
        raise Replan("远程铸门补给需要保留已装水桶，并用空桶装岩浆")
    shaft = memo.get_mine_shaft(dimension=dim)
    entry = tuple(shaft["entry"]) if shaft else None
    home_buried = below_surface(home)
    try:
        bank, filled = yield from scoop(target)
    except EnvBlocked as exc:
        if exc.missing_predicate == "portal_lava_sources":
            yield from return_home()
        raise
    yield from return_home()
    state.refresh_inventory(ex.client)
    check_context()
    if not state.count("water_bucket") or state.count("lava_bucket") != filled:
        raise Replan("回到铸门站位后未确认水桶与新装岩浆桶")
    if bank != home:
        card_hit("C-1249", "从已登记岩浆池装浆并沿干路返回原铸门站位")
    if filled > 1:
        card_hit("C-1322", f"一趟桶运带回 {filled} 桶岩浆，连续浇铸门框")
