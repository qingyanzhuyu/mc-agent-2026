"""Bounded, forward-only terrain repairs for Overworld surface landmarks."""
from __future__ import annotations

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav
from .base import rec
from .items import SkillTerrain, bare, best_pickaxe, is_clear_space, is_open_air_block, pick_placeable, total_placeable
from .observations import observe_block
from .reach_check import _protected
from .sightline import block_cell, can_reach_block, eye_to_block_dist, foot_center, offset_cell
from .voxel_cache import voxel_cache_for

_WATER = {"water", "flowing_water"}
_SOIL = frozenset({"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "clay", "moss_block"})
_ROCK = frozenset({"stone", "cobblestone", "andesite", "diorite", "granite", "tuff", "deepslate"})
_STOP = ("hurt", "death")


class SurfaceRepairMiss(nav.NavRouteBlocked):
    """No bounded repair, or a repair whose outcome could not be verified."""


def _clear(block):
    return is_clear_space(block) and bare(block.get("name")) != "void_air" and not nav._wet_block(block)


def _solid(block):
    return (bare(block.get("name")) in nav._HOP_SUPPORT
            and not nav._wet_block(block))


def _stand(read, cell):
    return _solid(read(offset_cell(cell, -1))) and all(_clear(read(offset_cell(cell, dy))) for dy in (0, 1))


def _climb(read, origin, front, protected):
    if not (_solid(read(front)) and _solid(read(offset_cell(front, 1))) and _stand(read, offset_cell(front, 2))):
        return None
    top = offset_cell(front, 2)
    upper_pad = offset_cell(origin, 1)
    if not (is_open_air_block(read(upper_pad), is_wet=nav._wet_block)
            and all(_clear(read(offset_cell(origin, dy))) for dy in (2, 3))):
        return None
    x, y, z = origin
    for dx, dz in nav._CARDINAL_DIRS:
        side = (x + dx, y, z + dz)
        if (side != front and _stand(read, side) and is_open_air_block(read(side), is_wet=nav._wet_block)
                and _clear(read(offset_cell(side, 2)))
                and not any(protected(p) for p in (side, upper_pad))):
            return (("place", side), ("move", offset_cell(side, 1)), ("place", upper_pad),
                    ("move", offset_cell(origin, 2)), ("move", top))
    return None


def _bridge(read, line, available, protected):
    actions = []
    for i, cell in enumerate(line):
        floor = offset_cell(cell, -1)
        if i and _stand(read, cell):
            return (*actions, ("move", cell))
        if i >= min(2, available) or protected(floor):
            break
        if not (all(is_open_air_block(read(offset_cell(cell, dy)), is_wet=nav._wet_block) for dy in (0, 1))
                and (is_open_air_block(read(floor), is_wet=nav._wet_block) or bare(read(floor).get("name")) in _WATER)):
            break
        # Do not extend over open sea or a cliff: each missing tread has a shallow bed.
        for depth in (2, 3):
            below = read(offset_cell(cell, -depth))
            if _solid(below):
                break
            if not (is_open_air_block(below, is_wet=nav._wet_block) or bare(below.get("name")) in _WATER):
                return None
        else:
            break
        actions.extend((("bridge", floor), ("move", cell)))
    return None


def _cuttable(read, cell, materials, protected):
    block = read(cell)
    if bare(block.get("name")) not in materials or block.get("diggable") is False or protected(cell):
        return False
    x, y, z = cell
    # Do not open a fluid pocket or undercut a gravity block.
    for p in ((x, y + 1, z), *((x + dx, y, z + dz) for dx, dz in nav._CARDINAL_DIRS)):
        side = read(p)
        name = bare(side.get("name"))
        if (not name or name in nav._UNSAFE_ROOF_BLOCKS or name in {"occluded", "unknown", "void_air"}
                or nav._wet_block(side)):
            return False
    return True


def _breach(read, line, materials, protected):
    actions = []
    cuts = 0
    for i, cell in enumerate(line):
        if i and _stand(read, cell):
            return (*actions, ("move", cell))
        if i == 3 or not _solid(read(offset_cell(cell, -1))):
            break
        blocked = [p for dy in (1, 0) if not _clear(read(p := offset_cell(cell, dy)))]
        cuts += len(blocked)
        if not blocked or cuts > 3 or not all(_cuttable(read, p, materials, protected) for p in blocked):
            break
        actions.extend(("dig", p) for p in blocked)
        actions.append(("move", cell))
    return None


def repair_surface_leg(ex, state, st, dest, *, check):
    """Repair one adjacent obstacle between verified dry stances, then return fresh status."""
    origin = block_cell(st["pos"])
    x, y, z = origin
    dx_goal, dz_goal = dest[0] - st["pos"][0], dest[2] - st["pos"][2]
    directions = [(dx, dz) for dx, dz in nav._order_directions(st["pos"], dest)
                  if dx * dx_goal + dz * dz_goal > 0]
    if not directions or st.get("on_ground") is not True:
        raise SurfaceRepairMiss("没有面向地标的干燥起步格")
    terrain = SkillTerrain(ex, (), fresh=True)
    read = terrain.block
    if not _stand(read, origin):
        raise SurfaceRepairMiss("起步格未确认干燥承重")
    approaches = []
    for dx, dz in directions:
        line = tuple((x + i * dx, y, z + i * dz) for i in range(1, 8))
        for i in range(4):  # Reuse a short, straight dry approach to the obstacle.
            if not _stand(read, line[i]):
                approaches.append((line[i - 1] if i else origin, line[:i], line[i:i + 4]))
                break
    if not approaches:
        raise SurfaceRepairMiss("短距离内未发现可安全修复的短坡、短沟对岸或可挖短障")
    state.refresh_inventory(ex.client)
    available = total_placeable(state)
    materials = _SOIL | _ROCK if best_pickaxe(state) else _SOIL
    protected = lambda p: _protected(state, p)
    tactics = (
        lambda start, line: _climb(read, start, line[0], protected) if available >= 2 else None,
        lambda _start, line: _bridge(read, line, available, protected) if available else None,
        lambda _start, line: _breach(read, line, materials, protected),
    )
    plan = next((tuple(("move", c) for c in prefix) + tail
                 for tactic in tactics for start, prefix, line in approaches if (tail := tactic(start, line))), None)
    if plan is None:
        raise SurfaceRepairMiss("近场未确认安全的短坡、短沟对岸或可挖短障")

    read = lambda p: observe_block(ex, p, force=True)
    current = origin
    for action, cell in plan:
        st = check()
        if block_cell(st["pos"]) != current or st.get("on_ground") is not True or not _stand(read, current):
            raise SurfaceRepairMiss(f"修路时未站稳在已核验格 {current}")
        if action == "move":
            if not _stand(read, cell) or (cell[1] > current[1] and not _clear(read(offset_cell(current, 2)))):
                raise SurfaceRepairMiss(f"修路落点已失去承重或净空 {cell}")
            pos = list(foot_center(cell))
            result = ex.move_to(pos=pos, rng=0, timeout=4, retries=0, stop_on=_STOP)
            current = cell
            args = {"pos": pos}
        elif action == "dig":
            if not (_cuttable(read, cell, materials, protected)
                    and can_reach_block(ex, st, cell, reject_waterlogged=True, face_fallback=True)):
                raise SurfaceRepairMiss(f"土石切点已变化或不可达 {cell}")
            card_hit("C-1184", f"地表地标短距破障 {cell}")
            result = ex.dig(list(cell), collect=False, retries=0, stop_on=_STOP)
            args = {"pos": list(cell)}
        else:
            bx, by, bz = cell
            anchors = (offset_cell(cell, -1), *((bx + dx, by, bz + dz) for dx, dz in nav._CARDINAL_DIRS))
            slot = read(cell)
            if (protected(cell) or nav.overlaps_player_aabb(st["pos"], cell)
                    or not any(_solid(read(p)) for p in anchors)
                    or eye_to_block_dist(st, cell) > nav.PLACE_REACH
                    or not (is_open_air_block(slot, is_wet=nav._wet_block)
                            or (action == "bridge" and bare(slot.get("name")) in _WATER))):
                raise SurfaceRepairMiss(f"垫块格已变化或不可达 {cell}")
            item = pick_placeable(state)
            sneak = action == "bridge" and not st.get("sneaking")
            try:
                if sneak:
                    ex.posture(sneak=True)
                card_hit("C-1184", f"地表地标{'搭桥' if action == 'bridge' else '垫高'} {cell}")
                result = ex.place(item, list(cell), retries=0, stop_on=_STOP)
            finally:
                if sneak:
                    nav._release_sneak(ex)
            args = {"pos": list(cell), "item": item}
        if action != "move":
            voxel_cache_for(state).invalidate(cell, dimension=state.world_scope()[0])
        yield rec("move_to" if action == "move" else "place" if action == "bridge" else action,
                  result, reason="landmark_surface_repair", **args)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("地标地形修路被打断或切换维度") from ApiError("interrupted", extra=result)
        if action == "dig" and not _clear(read(cell)):
            raise SurfaceRepairMiss(f"破障后未确认净空 {cell}")
        if action in ("place", "bridge"):
            if not _solid(read(cell)):
                raise SurfaceRepairMiss(f"未确认垫块承重 {cell}")
            state.refresh_inventory(ex.client)
    st = check()
    if block_cell(st["pos"]) != current or st.get("on_ground") is not True or not _stand(read, current):
        raise SurfaceRepairMiss(f"修路后未到达已核验落点 {current}")
    return st
