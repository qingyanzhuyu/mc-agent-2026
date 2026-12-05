"""Cast a mineable block in a dry mold instead of working over a lava pool."""
from contextlib import closing
from functools import cache

from ..cardhit import card_hit
from ..runtime import Replan
from .iron_lava import stationary_lava_footing
from .items import AIR, bare
from .mining_terrain import mining_block
from .nether_cast import _cast_cell, _lava_routes, _shaped_cell_peak, _solid_block, _work_steps
from .nether_mining import (
    _cast_status, _dig_obsidian, _durable_pick, _line_clear, _remember_dry_obsidian, _work_route_to,
)
from .nether_portal_supply import fetch_portal_lava
from .nether_site import _above, _cell, _ground, _neighbors, _pos, _walk
from .night_shelter import safe_for_night_work
from .sightline import DIG_EYE_REACH, eye_to_block_dist


def _mold_site(ex, status, home, stock):
    @cache
    def read(cell):
        return mining_block(ex, cell)

    x, y, z = home
    for distance in (4, 5, 3):
        for offset in (0, -1, 1, -2, 2):
            for pos, front in (((x + offset, y, z + distance), (0, -1)),
                               ((x + distance, y, z + offset), (-1, 0))):
                if (bare(read(pos).get("name")) not in AIR or not _solid_block(read(_ground(pos)))
                        or any(not _solid_block(read(_ground(p))) for p in _neighbors(pos))):
                    continue
                work = _work_steps(ex, pos, home, front)
                if work is not None:
                    peak = _shaped_cell_peak(ex, status, read, pos, front, work)
                    if peak is not None and peak <= stock:
                        return pos, front, work, peak
    return None


def cast_obsidian_in_mold(ex, state, goal_qty):
    item = "cobblestone"
    stock = state.count(item)
    if (state.count("obsidian") >= goal_qty or not stock
            or not state.count("water_bucket") or not _durable_pick(state)):
        return
    if not (state.count("lava_bucket") or state.count("bucket")):
        return
    status = state.refresh_status(ex.client, max_age_s=0)
    if (not stationary_lava_footing(ex, status)
            or not safe_for_night_work(state, status, clear_dist=8.0, min_hp=8.0)):
        return
    home = _cell(_pos(status))
    health, scope, epoch, hurt = state.hp, state.world_scope(), ex._preempt_epoch, state.last_hurt_at
    if scope[0] != "overworld":
        return
    _cast_status(ex, state, home, health)
    if (site := _mold_site(ex, status, home, stock)) is None:
        return
    pos, front, work, peak = site
    stairs, route = work
    base = stairs[0]
    # The stairs and mold are removed between pours; the verified base stays dry.
    reserved = {pos, _above(pos), *stairs[1:], *_neighbors(pos)}
    rows = _lava_routes(ex, state, base, goal_qty - state.count("obsidian"), reserved, require_all=False)
    if not (state.count("lava_bucket") or rows):
        return

    def confirm():
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt
                or state.hp < health or state.safety_intent):
            raise Replan("就地浇铸黑曜石期间受伤、切换世界或被抢占")

    def checked(actions):
        with closing(actions):
            for record in actions:
                yield record
                confirm()

    confirm()
    yield from checked(_walk(ex, state, route, "overworld"))
    reused = False
    while state.count("obsidian") < goal_qty and _durable_pick(state) and (state.count("lava_bucket") or rows):
        if not state.count("water_bucket") or state.count(item) < peak:
            return
        if reused:
            # Dig collection may have moved us closer to the block. Rejoin the
            # same base only if needed, rather than returning to the old home.
            here = _cell(_pos(state.st))
            if here != base:
                back = _work_route_to(ex, here, (base,), max_steps=4) if here[1] == base[1] else None
                if not back:
                    raise Replan("收取铸造黑曜石后未确认回到模具基址的干路")
                yield from checked(_walk(ex, state, back, "overworld"))
        _cast_status(ex, state, base, health)
        confirm()
        card_hit("C-1314", "从核验干地使用圆石模具浇铸独立黑曜石块")
        # The shaped caster verifies drainage before removing containment and stairs.
        yield from checked(_cast_cell(ex, state, pos, base, front, item, rows, health, None, (stairs, ()),
                                      resupply=fetch_portal_lava, mold_peak=peak,
                                      on_cast=lambda cell: _remember_dry_obsidian(state, cell, "overworld")))
        status = _cast_status(ex, state, base, health)
        confirm()
        if eye_to_block_dist(status, pos) > DIG_EYE_REACH or not _line_clear(ex, status, pos):
            raise Replan("模具拆除后未确认黑曜石采面可达")
        if not (yield from _dig_obsidian(ex, state, pos, "overworld", dry=True, reach=DIG_EYE_REACH,
                                        check=confirm)):
            return
        if reused:
            card_hit("C-1355", "在同一干燥模具基址再次浇铸并实收黑曜石，未绕回起点")
        reused = True
