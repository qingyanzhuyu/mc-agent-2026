"""Stationary surface-box cover for a stalled close retreat."""
from __future__ import annotations

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .camp_plan import is_protected_cell, record_protected_cell, state_dim
from .combat_control import check_interrupted
from .items import OPEN_AIR, bare, best_pickaxe
from .nav import PLACE_REACH, overlaps_player_aabb
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block, feet_pos
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_PLACE_MISSES = frozenset({
    "blocked_by_self", "cannot_place", "missing_item", "no_support", "occupied", "out_of_reach",
    "place_failed", "protected_region", "target_occupied",
})


def emergency_stalled_cover(ex, state, st, target, check_stance, *, cobblestone_only=False):
    """Yield each placement; return true only for verified cover at the original foot cell.

    ``check_stance(fresh)`` must confirm that the caller's scope and dry stance are still safe.
    """
    from . import night_shelter as box

    origin = block_cell(st["pos"])
    dim = state_dim(state)
    client = ex.client

    def on_origin(fresh):
        return (check_stance(fresh) and fresh.get("pos") is not None and block_cell(fresh["pos"]) == origin)

    if state.inventory_dirty:
        state.refresh_inventory(client)
    pick = best_pickaxe(state)
    if cobblestone_only and pick and (count := state.count("cobblestone")):
        items = ("cobblestone",)
        if count < 9:
            # A pick is only needed to harvest the first rock; soil or planks can close the rest.
            extra, _ = box._pickless_box_stock(state, allow_rock=True)
            items = ("cobblestone", *(item for item in extra if item != "cobblestone"))
            count = sum(state.count(item) for item in items)
            if len(items) > 1:
                card_hit("C-1391", "L5 圆石不足九块，混入泥土或木板补齐围盒")
    else:
        items, count = box._pickless_box_stock(state, allow_rock=pick is not None)
    if not count:
        return False
    probe = box._box_probe_cells(origin)
    floor, feet, head = box._landing_cells(origin)
    snap = box._terrain(client, probe, dimension=dim, force=True, reason="原地紧急围盒预检承重、墙顶与出口")
    ice = box._dry_box_ice(snap.get(floor))

    def dry_stand(terrain):
        return (box._surface_footing(terrain, floor, allow_ice=ice)
                and box._has_dry_clearance(terrain.get(feet), terrain.get(head)))

    if not dry_stand(snap):
        return False
    # No temporary inside prop: it requires stepping outside and re-entering.
    plan = box._plan_surface_box(snap, origin, count, None)
    if plan is None or not (order := plan["order"]):
        return False
    memo = memo_for(state)
    spawn = memo.get_spawn(dimension=dim)
    if any(box._block_name(snap[cell]) not in OPEN_AIR or box._in_spawn_column(cell, spawn)
           or memo.is_respawn_bed_cell(cell, dimension=dim) for cell in order):
        return False

    def reachable(fresh, cell, terrain, *, placing):
        if placing and overlaps_player_aabb(feet_pos(fresh), cell):
            return False
        return can_reach_block(
            ex, fresh, cell, reach=PLACE_REACH if placing else DIG_EYE_REACH,
            sneaking=True if placing else None, passable=box._CAP_SIGHT_PASSABLE,
            reject_waterlogged=True, read_block=terrain.get,
        )

    st = state.refresh_status(client, max_age_s=0)
    if not on_origin(st):
        return False
    projected = snap.copy()
    for cell in order:
        if not reachable(st, cell, projected, placing=True):
            return False
        projected[cell] = {"name": "dirt"}

    # Preserve a walkable exit as late as possible. Prefer the farther side on a tie.
    index = {cell: i for i, cell in enumerate(order)}
    threat = target.get("pos")

    def exit_rank(route):
        cell, cut = route
        distance = (cell[0] - threat[0]) ** 2 + (cell[2] - threat[2]) ** 2 if threat is not None else 0
        return min((index[c] for c in cut), default=len(order)), distance

    def reachable_cut(cut, terrain, fresh):
        # The regular box exit cuts upper blocks before lower ones.
        opened = terrain.copy()
        for cell in cut:
            if not reachable(fresh, cell, opened, placing=False):
                return False
            opened[cell] = {"name": "air"}
        return True

    exits = sorted(box._box_exits(projected, origin, index, allow_ice=ice), key=exit_rank, reverse=True)
    exit_route = next((route for route in exits if reachable_cut(route[1], projected, st)), None)
    if exit_route is None:
        return False
    exit_cell, cut = exit_route
    plan.update(exit=exit_cell, ice_box=ice)
    info = box.NightShelter._shelter_info(plan, snap, *origin, dim)
    info["stalled_recovery"] = True
    placed = {}
    cache = voxel_cache_for(state)
    remaining = {item: state.count(item) for item in items}
    final_cell = order[-1]
    shell = box._box_shell(origin)
    verify_cells = tuple(c for c in probe if c[::2] in (origin[::2], exit_cell[::2])
                         or (c in index and c not in shell))
    shelter = box.NightShelter()

    def verify_and_record():
        observed = box._terrain(client, verify_cells, dimension=dim, force=True, reason="紧急围盒鲜读复核干地与可拆出口")
        fresh = state.refresh_status(client, max_age_s=0)
        if (not on_origin(fresh) or not dry_stand(observed)
                or any(box._block_name(observed.get(c)) != placed[c] or not box._known_box_solid(observed.get(c))
                       for c in placed if c in cut or c not in shell)
                or not any(route == exit_route for route in box._box_exits(observed, origin, set(cut), allow_ice=ice))
                or not reachable_cut(cut, observed, fresh)):
            return False
        info["exit_pick_uses"] = sum(box._can_dig_cell(observed[c], has_pick=True, allow_planks=True)[1] for c in cut)
        if any(is_protected_cell(c) or not box._can_dig_cell(observed[c], has_pick=True, allow_planks=True)[0] for c in cut):
            return False
        shelter._record_built_box(ex, state, info, placed, {})
        card_hit("C-1328", "撤退停滞后原脚格四壁封顶，核验干燥站位和可拆出口")
        return True

    for cell in order:
        target_snap = box._terrain(client, (cell,), dimension=dim, force=True, reason="紧急围盒鲜读待放空气格")
        st = state.refresh_status(client, max_age_s=0)
        if (not on_origin(st) or is_protected_cell(cell) or box._block_name(target_snap[cell]) not in OPEN_AIR
                or not shelter._can_place_cap(ex, st, cell)):
            return False
        item = next(i for i in items if remaining[i])
        pos = list(cell)
        # Unlike NightShelter._place_cell, this path never digs cover, adjusts stance, or retries.
        try:
            result = ex.place(item, pos=pos, stop_on=("death",), retries=0)
        except (ApiError, Replan) as exc:
            code, _ = failure(exc)
            if code == "protected_region":
                record_protected_cell(cell, memo, dim)
            yield rec("place", item=item, pos=pos, tactical="stalled_cover", error_code=code)
            if code not in _PLACE_MISSES or "抢占" in str(exc):
                raise
            return False
        finally:
            cache.invalidate(cell, dimension=dim)
        record = rec("place", result, item=item, pos=pos, tactical="stalled_cover")
        if result.get("interrupted_by") or result.get("dimension_changed") or result.get("stop_reason") == "interrupted":
            yield record
            check_interrupted(result)
        if bare(result.get("placed")) != item:
            yield record
            return False
        placed[cell] = item
        remaining[item] -= 1
        yield record
        if cell == final_cell:
            return verify_and_record()
    return False
