"""Prepare one brewing base from a verified source without consuming a carried water bucket."""
from functools import cache
from itertools import product

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .camp_plan import is_protected_cell
from .field import LocalMoveMiss, _grounded, scan_blocks
from .interaction import use_item_on
from .items import AIR, bare
from .nether_cast import _fill, _interact_here, _pour_air, _solid_block, _top_visible, _water
from .nether_site import _neighbors
from .observations import observe_block
from .recipes import craft_recipe
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .t2_overworld import _approach
from .voxel_cache import voxel_cache_for
from .water_source import remembered_water
from .world_memo import memo_for

WATER_RADIUS = 16
_WATER_PASSABLE = AIR | {"water"}
_STOP = ("hurt", "death")


def water_available(state):
    if state.world_scope()[0] != "overworld":
        return False
    if state.count("water_bucket"):
        return True
    st = state.st
    return bool(st.get("pos") and (
        voxel_cache_for(state).observed_positions(("water",), dimension="overworld", origin=st["pos"],
                                                 radius=WATER_RADIUS, after=0)
        or any(eye_to_block_dist(st, p) <= WATER_RADIUS for p in remembered_water(state))
    ))


def _fill_bottle(ex, state, pos, check):
    st = check()
    if not (_water(observe_block(ex, pos, force=True)) and _interact_here(st, pos)
            and can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, passable=_WATER_PASSABLE)):
        raise Replan("装水瓶前未确认视线内的静止水源")
    before = state.count("potion")
    # Official §4.4 routes bottle filling through /interact, not /use_item (§4.5).
    ev = yield from use_item_on(ex, state, pos, "glass_bottle", stop_on=_STOP)
    check()
    receipt = ev["receipt"]
    if receipt.get("interrupted_by") or receipt.get("dimension_changed") or state.count("potion") <= before:
        raise Replan("装瓶后未确认水瓶入包")
    card_hit("C-1415", "从复核过的水源装瓶并确认 potion 入包")


def _basin(ex, st, read):
    x, y, z = block_cell(st["pos"])
    dirt = None
    cells = ((x + dx, y - 1, z + dz) for dx, dz in product(range(-2, 3), repeat=2)
             if dx or dz)
    for pos in sorted(cells, key=lambda p: eye_to_block_dist(st, p)):
        if is_protected_cell(pos) or not _interact_here(st, pos):
            continue
        block = read(pos)
        name = bare(block.get("name"))
        dig = name in ("dirt", "grass_block") and block.get("diggable") is not False and _solid_block(block)
        if name not in AIR and not dig:
            continue
        px, py, pz = pos
        if (bare(read((px, py + 1, pz)).get("name")) in AIR
                and (can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, read_block=read) if dig
                     else _top_visible(ex, st, pos, read_block=read))
                and all(_solid_block(read(p)) for p in ((px, py - 1, pz), *_neighbors(pos)))):
            if not dig:
                return pos, False
            # Prefer a natural dip before changing the ground.
            dirt = (pos, True) if dirt is None else dirt
    return dirt


def _fill_from_bucket(ex, state, check):
    st = check()
    read = cache(lambda pos: observe_block(ex, pos, force=True))
    if (site := _basin(ex, st, read)) is None:
        return False
    pos, dig = site
    if dig:
        if state.is_in_sealed_shelter() or memo_for(state).is_blocked(pos, dimension="overworld"):
            return False
        receipt = ex.dig(list(pos), collect=False, stop_on=_STOP)
        yield rec("dig", receipt, pos=list(pos), purpose="brewing_water_basin")
        check()
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("开挖临时水槽被中断")
        card_hit("C-1415", "从干地开挖一格受控水槽以便倒桶装瓶")
    yield from _pour_air(ex, state, pos, "water_bucket", check)
    card_hit("C-1415", "没有可触达天然水源，从随身水桶在封闭水槽中临时倒水")
    try:
        yield from _fill_bottle(ex, state, pos, check)
    except Replan as exc:
        code, detail = failure(exc)
        if code not in ("replan", "cannot_interact") or detail.get("interrupted_by") or detail.get("dimension_changed"):
            raise
        yield from _fill(ex, state, pos, "water_bucket", check, _water)
        raise
    yield from _fill(ex, state, pos, "water_bucket", check, _water)
    return True


def fill_brewing_bottle(ex, state):
    scope, epoch, hurt = state.world_scope(), ex._preempt_epoch, state.last_hurt_at

    def check():
        st = state.refresh_status(ex.client, max_age_s=0)
        if (scope[0] != "overworld" or state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.last_hurt_at > hurt or not state.ready or st.get("alive") is False
                or st.get("on_ground") is False or st.get("in_water") or st.get("in_lava")
                or not _grounded(ex, st)):
            raise Replan("装水瓶需保持主世界干燥承重站位且未受伤或被抢占")
        return st

    check()
    if not state.count("glass_bottle"):
        yield from craft_recipe(ex, state, "glass_bottle")
    scan = scan_blocks(ex, state, "water", radius=WATER_RADIUS, limit=8, properties={"level": "0"}, verify=False)
    if not scan["ready"]:
        raise Replan("装水瓶扫描时区块未就绪")
    st = check()
    candidates = sorted((tuple(row["pos"]) for row in scan["blocks"]), key=lambda p: eye_to_block_dist(st, p))
    for pos in candidates:
        if not _water(observe_block(ex, pos, force=True)):
            continue
        if not _interact_here(state.st, pos) or not can_reach_block(ex, state.st, pos, reach=STATION_EYE_REACH):
            try:
                yield from _approach(ex, state, pos, reach=3, max_distance=WATER_RADIUS, is_block=True,
                                     passable=_WATER_PASSABLE, rng=0.5)
            except (EnvBlocked, LocalMoveMiss):
                check()
                continue
        st = check()
        if _interact_here(st, pos) and can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, passable=_WATER_PASSABLE):
            yield from _fill_bottle(ex, state, pos, check)
            return
    if state.count("water_bucket") and (yield from _fill_from_bucket(ex, state, check)):
        return
    raise EnvBlocked("附近无可触达的静止水源或安全临时水槽", missing_predicate="brewing_water",
                     searched_volume=f"半径 {WATER_RADIUS} 格水源及近身干地", wake_on="chunk_moved")
