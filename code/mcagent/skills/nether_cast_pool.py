"""Use two observed stationary edge sources as the portal sill."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import Replan
from .iron_lava import observe_lava_source, plug_lava_flows, remember_lava_stance
from .items import AIR, bare
from .mining_terrain import mining_name
from .nether_cast import (
    _cool_at, _fresh, _guard, _lava, _put, _remove, _reverse_route, _solid, _step, _top_visible, _wait_dry,
    dry_bank_routes,
)
from .nether_site import OBSIDIAN, _above, _center, _ground, _neighbors, _standable, _walk
from .world_memo import memo_for


def pool_bases(ex, sources):
    verified = {p for p in sources if _sill_source(ex, p)}
    for a in sources:
        if a not in verified:
            continue
        x, y, z = a
        for b, base, axis in (((x + 1, y, z), (x - 1, y, z), "x"),
                              ((x, y, z + 1), (x, y, z - 1), "z")):
            if b in verified and all(any(_solid(ex, p) for p in _neighbors(sill) if p not in (a, b))
                                     for sill in (a, b)):
                yield base, axis


def _sill_source(ex, sill):
    block = _fresh(ex, sill)
    return (bare(block.get("name")) == "lava" and _lava(block)
            and mining_name(ex, _above(sill), force=True) in AIR)


def _dry_above(ex, stand, water, sill):
    # Flow cannot climb to the tread; the support beneath the tread is solid too.
    return (stand[1] > water[1] and stand[::2] not in (water[::2], sill[::2])
            and _solid(ex, _ground(_ground(stand))))


def plan_pool_bottom(ex, state, start, bottom, item):
    low, high = start[1] - 2, start[1] + 1
    result = []
    for sill in bottom:
        for lip in _neighbors(sill):
            water = _above(lip)
            if not _solid(ex, lip) or mining_name(ex, water, force=True) not in AIR:
                continue
            adjacent = _neighbors(water)
            banks = (p for p in (start, *adjacent, *map(_above, adjacent))
                     if max(low, water[1]) <= p[1] <= high)
            for bank, route in dry_bank_routes(ex, start, banks, min_y=low, max_y=high,
                                               max_steps=8, reserved=()):
                for pad in (None, *_neighbors(bank)):
                    stand = bank if pad is None else _above(pad)
                    if not _dry_above(ex, stand, water, sill):
                        continue
                    if pad is not None and mining_name(ex, _above(_above(bank))) not in AIR:
                        continue
                    place_pad = pad is not None and not _standable(ex, stand)
                    if place_pad and (not item or any(
                            mining_name(ex, p, force=True) not in AIR for p in (pad, stand, _above(stand)))):
                        continue
                    if _top_visible(ex, {**state.st, "pos": _center(stand)}, water):
                        result.append((sill, water, bank, stand, pad if place_pad else None, route))
                        break
                else:
                    continue
                break
            else:
                continue
            break
        else:
            return None
    return result


def cast_pool_bottom(ex, state, start, plan, item, *, on_cast=None):
    health = state.refresh_status(ex.client, max_age_s=0).get("health", 20)
    for sill, water, bank, stand, pad, route in plan:
        if mining_name(ex, sill, force=True) == OBSIDIAN:
            if on_cast is not None:
                on_cast(sill)
            continue  # A preceding pour may have reached both sill cells.
        steps = any(p[1] != start[1] for p in route)
        yield from _walk(ex, state, route, "overworld", allow_steps=steps)
        if steps:
            card_hit("C-1288", "门底取水站位改走已核验的干燥单格台阶")
        owned = []
        if pad is not None:
            yield from _put(ex, state, pad, item, owned, lambda: _guard(ex, state, bank, health))
        if stand != bank:
            yield from _step(ex, state, bank, stand, health)
        check = lambda: _guard(ex, state, stand, health)
        status = check()
        if (not _dry_above(ex, stand, water, sill) or not observe_lava_source(ex, state, sill)
                or mining_name(ex, _above(sill), force=True) not in AIR
                or not _solid(ex, _ground(water)) or mining_name(ex, water, force=True) not in AIR
                or not _top_visible(ex, status, water)):
            raise Replan("池边门底或干燥高位投水站位已变更")
        if not (yield from plug_lava_flows(ex, state, status, sill)):
            memo_for(state).record_lava_failure(sill)
            raise Replan("池边门底未能挡住流浆")
        remember_lava_stance(ex, state, check(), sill, route=route)
        # Click the air above the verified lip (gateway forces the lip's top face).
        # Water flows sideways, then drops onto the lower existing lava source.
        yield from _cool_at(ex, state, sill, water, water, check, pool=True, on_cast=on_cast)
        if len(route) > 6 or any(p[1] < start[1] - 1 for p in route):
            card_hit("C-1355", "经新增长度或下降两格的干燥台阶浇成池边门底")
        memo_for(state).record_lava_success(sill)
        card_hit("C-1232", "池边门底源格已凝固，登记岩浆处成功")
        retreat = _reverse_route(start, route)
        yield from _wait_dry(ex, (bank, *retreat), check, stands=True)
        if stand != bank:
            yield from _step(ex, state, stand, bank, health)
        for p in owned:
            yield from _remove(ex, state, p, item, lambda: _guard(ex, state, bank, health))
        yield from _walk(ex, state, retreat, "overworld", allow_steps=steps)
