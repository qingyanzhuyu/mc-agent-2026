"""Retreat along a known dry mineshaft and seal the ascent without digging a new route."""
from __future__ import annotations

import math
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, State, is_mine_night_window
from .base import failure, rec
from .camp_plan import is_protected_cell
from .items import bare, is_open_air_block
from .mine_return import _dry_reentry_cells, checkpoint_iron_route, iron_reentry_stance_safe
from .mine_shaft import shaft_entry_cooling
from .mining import SOLID_SUPPORT
from .mining_terrain import mining_blocks
from .sightline import Cell, block_cell
from .surface_return import remember_underground
from .world_memo import memo_for


_MINE_REFUGE_BACKOFF_S = 120.0
_MineRefugeKey = tuple[tuple[str, int, int], Cell]
_MINE_REFUGE_MISSES: WeakKeyDictionary[State, dict[_MineRefugeKey, float]] = WeakKeyDictionary()


def _seal_refuge_stair(ex, state, st, landing, rear, live_stance):
    from .mine_shelter import (
        KIND, _REFUGE_PICKS, _building_seal, _can_place_from, _picks, _place, _read, _up,
    )
    from .night_shelter import _is_solid_stable

    cobble = min(2, state.count("cobblestone"))
    if cobble + state.count("dirt") < 2 or not _picks(state, 2, _REFUGE_PICKS):
        return
    floor, head = _up(rear, -1), _up(rear)
    plugs = (rear, head)
    snap = _read(ex, (floor, *plugs))
    if not _is_solid_stable(snap[floor]) or any(
        not is_open_air_block(snap[p]) or is_protected_cell(p) or not _can_place_from(ex, st, p, cache=snap)
        for p in plugs
    ):
        return

    materials = {p: "cobblestone" if i < cobble else "dirt" for i, p in enumerate(plugs)}
    info = {
        "kind": KIND, "scope": state.world_scope(), "dim": "overworld", "pos": landing, "cap": head,
        "mine_cells": {landing: None}, "exit_cells": (rear,), "exit_pick_uses": 2, "breach_plugs": (),
        "exit_plan": {"seal_cells": plugs, "materials": materials}, "refuge_only": True,
        "entered_at": monotonic(),
    }
    # The lower plug provides support for the upper one. The common exit opens them in reverse.
    with _building_seal(state, info, plugs):
        for cell in plugs:
            live = live_stance()
            if not is_mine_night_window(live) or not is_open_air_block(_read(ex, (cell,))[cell]):
                raise Replan("封堵避险台阶的时段或开口已变化")
            yield from _place(ex, state, live, cell, materials[cell])
    card_hit("C-996", "矿梯避险落脚后只封堵上行台阶脚高与头高，保留已登记出口")


def mine_refuge_route(state, st, *, radius=48):
    scope = state.world_scope()
    if scope[0] != "overworld" or not iron_reentry_stance_safe(st):
        return ()
    shaft = memo_for(state).get_mine_shaft(dimension="overworld")
    if not shaft or shaft["entry"][1] - shaft["lowest_y"] < 2:
        return ()
    entry = block_cell(shaft["entry"])
    if (math.dist(st["pos"], (entry[0] + 0.5, entry[1], entry[2] + 0.5)) > radius
            or shaft_entry_cooling(state, entry, dimension="overworld")):
        return ()
    misses = _MINE_REFUGE_MISSES.get(state)
    if misses and (until := misses.get((scope, entry))) is not None and monotonic() < until:
        return ()
    # Checkpoint geometry (including old straight shafts) is a proposal, not live terrain.
    route = checkpoint_iron_route(shaft)[:9]
    return route if route and route[-1][1] <= entry[1] - 2 else ()


def retreat_to_mine(ex, state, st):
    scope = state.world_scope()
    if not (route := mine_refuge_route(state, st)):
        return False
    epoch, hurt_at = ex._preempt_epoch, state.last_hurt_at
    hp = state.hp
    entry = route[0]
    here = block_cell(st["pos"])
    start = route.index(here) if here in route else 0

    def check_stance(status, target):
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt_at
                or state.hp < hp or state.get_recent_hurt(max_age_s=3)
                or not iron_reentry_stance_safe(status) or block_cell(status["pos"]) != target):
            raise Replan("退入矿道时落脚、敌情或会话已变化")

    def covered(cell):
        x, y, z = cell
        cells = ((x, y + 2, z), (x, y + 3, z))
        return any(bare(block.get("name")) in SOLID_SUPPORT for block in
                   mining_blocks(ex, cells, force=True).values())

    # Preflight a contiguous dry prefix to a positively observed underground landing.
    end = None
    for i in range(start + 1, len(route)):
        if not _dry_reentry_cells(ex, route[i - 1], (route[i],)):
            break
        if route[i][1] <= entry[1] - 2 and covered(route[i]):
            end = i
            break
    if end is None:
        now = monotonic()
        misses = _MINE_REFUGE_MISSES.get(state)
        active = {key: until for key, until in misses.items()
                  if key[0] == scope and until > now} if misses else {}
        active[scope, entry] = now + _MINE_REFUGE_BACKOFF_S
        _MINE_REFUGE_MISSES[state] = active
        card_hit("C-1389", "矿梯未确认连续干路与顶板，按井口退避 120 秒")
        return False

    check_stance(state.refresh_status(ex.client, max_age_s=0), here)
    for i in range(start + int(here == route[start]), end + 1):
        target = route[i]
        # Recheck after each move; a wet or collapsed tread is never followed.
        if i and not _dry_reentry_cells(ex, route[i - 1], (target,)):
            raise Replan("已知矿梯复检不再干燥可通行")
        check_stance(state.snapshot(), here)
        x, y, z = target
        dest = [x + 0.5, float(y), z + 0.5]
        try:
            result = ex.move_to(pos=dest, rng=0, timeout=12.0 if i == 0 else 3.0,
                                retries=0, stop_on=("hurt", "death"))
        except Replan as exc:
            yield rec("move_to", pos=dest, phase="night_mine_refuge", error_code=failure(exc)[0])
            raise
        yield rec("move_to", result, pos=dest, phase="night_mine_refuge")
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("退入矿道时移动被中断") from ApiError("interrupted", extra=result)
        here = target
        check_stance(state.refresh_status(ex.client, max_age_s=0), here)
    if not covered(route[end]):
        raise Replan("抵达已知矿道，但未重新确认顶板")
    remember_underground(state, refuge_entry_y=entry[1])
    card_hit("C-615", "围盒无解后已沿复核干燥的旧矿梯退入有顶板的矿道")
    state.refresh_inventory(ex.client)
    if state.in_safe_mode or not is_mine_night_window(state.snapshot()):
        return True

    from .mine_shelter import MineSealUnavailable, can_seal_mine, seal_mine

    def live_stance():
        live = state.refresh_status(ex.client, max_age_s=0)
        check_stance(live, here)
        if state.in_safe_mode or (state.safety_intent or {}).get("severity") == "urgent":
            raise Replan("矿梯避险封口期间已交回安全层")
        return live

    st = live_stance()
    if not is_mine_night_window(st):
        return True
    if can_seal_mine(state, st):
        try:
            yield from seal_mine(ex, state, st)
        except MineSealUnavailable:
            st = live_stance()
        else:
            card_hit("C-996", "矿梯避险落脚后转入已确认的完整矿道封口")
            return True
    if is_mine_night_window(st):
        yield from _seal_refuge_stair(ex, state, st, here, route[end - 1], live_stance)
    return True
