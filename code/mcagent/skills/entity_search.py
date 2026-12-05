"""Bounded L2 entity discovery using live observations and remembered landmarks."""
from __future__ import annotations

import math
from contextlib import closing

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure
from .buried_landmark import is_buried_route_failure, shallow_cave_anchor
from .field import scan_entities
from .items import bare
from .landmark_nav import (
    _SAFETY_PAUSE, LandmarkRouteBlocked, _check_landmark_damage, _check_landmark_interruption,
    _landmark_dimension, goto_known_landmark_or_biome,
)
from .sightline import eye_to_block_dist
from .world_memo import memo_for

WIDE_ENTITY_RADIUS = 96
_MAX_ANCHORS = 3
_EMPTY_COOLDOWN_S = 120
_ARRIVAL_RANGE = 4


def _rescan_route(ex, state, route, scan_local, check, before, pause, kind, on_travel_leg):
    """Scan after successful move reports, closing the route before handoff."""
    with closing(route):
        while True:
            try:
                step = next(route)
            except StopIteration as done:
                return done.value, []
            yield step
            result = step.get("result") or {}
            # Excavation substeps are not travel legs: the route must commit its new stair.
            if (step["op"] != "move_to" or not step.get("landmark") or step.get("error_code") or result.get("ok") is False
                    or result.get("interrupted_by") or result.get("dimension_changed")):
                continue
            after = state.refresh_status(ex.client, max_age_s=0)
            check()
            _check_landmark_damage(before, after, pause)
            if on_travel_leg is not None and after.get("on_ground") is not False:
                on_travel_leg(kind, before)
            before = after
            if after.get("on_ground") is not False and (rows := scan_local()):
                return True, rows


def search_entities(
    ex, state, types, radius: int, msg: str, pred: str, *, landmarks: str = "", select=None,
    wake_on: str = "chunk_moved", allow_excavate=False, before_travel=None,
    on_scan_miss=None, at_empty_anchor=None, max_distance: float = math.inf,
    strict_cave_entry: bool = False, on_travel_leg=None, empty_anchor_region=None,
    anchors=None, stance_ready=None, max_legs: int | None = None,
):
    """Search live entities, then a snapshot of default or caller-supplied (kind, cell, stale) anchors."""
    scope = state.world_scope()
    epoch = ex._preempt_epoch
    species = (bare(types),) if isinstance(types, str) else tuple(map(bare, types))
    tags = landmarks.split("|")
    wide = max(radius, WIDE_ENTITY_RADIUS)
    memo = memo_for(state)
    dim = _landmark_dimension(state)
    # Observations can add new memo pins. A rejected live hit must not become a
    # fallback destination for the very same search.
    if anchors is not None:
        candidates = list(anchors)
    else:
        candidates = memo.entity_search_anchors(landmarks, species, dimension=dim) if landmarks else []

    def scan(distance):
        obs = scan_entities(ex, state, species, radius=distance)
        if not obs["ready"] or state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("搜索实体时世界未就绪、已变化或被抢占")
        rows = [row for row in obs["entities"] if row.get("alive") is not False and row.get("health") != 0]
        if select is not None and rows:
            rows = select(rows, distance)
        for row in rows:
            name = bare(row.get("name"))
            if name in tags:
                memo.record_landmark(name, row["pos"], dimension=scope[0], meta={"entity": name})
        return rows

    def expanded():
        if wide != radius and (rows := scan(wide)):
            card_hit("C-1081", f"{pred} 在放大至 {wide} 格后找到目标")
            return rows
        return []

    if rows := scan(radius) or expanded():
        return rows
    if on_scan_miss is not None and (rows := (yield from on_scan_miss())):
        return rows

    def pause():
        return Replan(_SAFETY_PAUSE)

    def check():
        _check_landmark_interruption(ex, state, scope, epoch, pause)
        if before_travel is not None:
            before_travel(state.st)

    tried = set()
    empty = False
    last_route = None
    for _ in range(_MAX_ANCHORS):
        available = []
        for kind, cell, stale in candidates:
            if cell in tried or memo.is_blocked(cell, dimension=dim, category="landmark"):
                continue
            if empty_anchor_region is not None and memo.is_region_blocked(*empty_anchor_region(dim, cell)):
                continue
            distance = eye_to_block_dist(state.st, cell)
            if distance <= max_distance:
                available.append((stale, distance, kind, cell))
        if not available:
            break
        stale, distance, kind, cell = min(available)
        tried.add(cell)
        if not stale and any(other_stale and other_distance < distance
                             for other_stale, other_distance, _, _ in available):
            card_hit("C-1081", f"{pred} 优先前往 {kind}，不先追过期实体锚点")
        check()
        cave_kind = "lush_caves" if kind == "axolotl" else kind
        if distance > _ARRIVAL_RANGE or (
            allow_excavate and shallow_cave_anchor(cave_kind, state.st, cell)
        ):
            card_hit("C-1081", f"{pred} 两轮扫空，改走记忆地标 {kind} {cell}")
            route = goto_known_landmark_or_biome(
                ex, state, kind, rng=_ARRIVAL_RANGE, min_dist=0, only_anchor=cell,
                allow_excavate=allow_excavate() if callable(allow_excavate) else allow_excavate,
                respect_region_cooldown=False, strict_cave_entry=strict_cave_entry,
                check_status=before_travel, stance_ready=stance_ready, max_legs=max_legs,
            )
            try:
                arrived, rows = yield from _rescan_route(
                    ex, state, route, lambda: scan(radius), check, state.st, pause, kind, on_travel_leg,
                )
            except Replan as err:
                check()
                _, extra = failure(err)
                if (extra.get("interrupted_by") or extra.get("dimension_changed")
                        or extra.get("cause") in ("hurt", "death", "stop")
                        or not (isinstance(err, LandmarkRouteBlocked) or is_buried_route_failure(err))):
                    raise
                last_route = err
                if not memo.is_blocked(cell, dimension=dim, category="landmark"):
                    memo.mark_unreachable(cell, dimension=dim, category="landmark",
                                          error_code="route_blocked", cooldown_s=_EMPTY_COOLDOWN_S)
                continue
            if rows:
                card_hit("C-1081", f"前往 {kind} 途中发现 {pred}，就地交给技能")
                return rows
            if not arrived:
                continue
            if rows := scan(radius) or expanded():
                return rows
        if at_empty_anchor is not None and (rows := (yield from at_empty_anchor(kind, cell))):
            check()
            return rows
        check()
        empty = True
        if empty_anchor_region is None:
            memo.mark_unreachable(cell, dimension=dim, category="landmark",
                                  error_code="entity_search_empty", cooldown_s=_EMPTY_COOLDOWN_S)
        else:
            memo.record_blocked_region(*empty_anchor_region(dim, cell), ttl_s=_EMPTY_COOLDOWN_S)
            card_hit("C-1205", f"{pred} 在地标 {kind} {cell} 扫空，冷却目标区块")
        card_hit("C-1081", f"{pred} 在地标 {kind} {cell} 扫空，冷却并换下一个")
    if last_route is not None and not empty:
        raise last_route
    raise EnvBlocked(msg, missing_predicate=pred, searched_volume=f"半径 {wide} 格实体及已知地标", wake_on=wake_on)
