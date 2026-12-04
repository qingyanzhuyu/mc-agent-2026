"""生存与农牧技能共用的近场观察和库存计算。"""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .field import move_local
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, SkillTerrain, is_standable_top, standing_cells
from .observations import completed_advancements
from .observations import refresh_inventory as _fresh_inventory
from .recipes import RECIPES
from .sightline import block_center, can_see_block, eye_to_point_dist


_SUPPORT = frozenset(PLACEABLE_BLOCKS) | {
    "grass_block", "coarse_dirt", "rooted_dirt", "sand", "gravel", "clay", "moss_block",
    "bedrock", "deepslate", "stone_bricks", "bricks", "blackstone", "soul_soil",
}
_PLANKS = tuple(item for item in RECIPES if item.endswith("_planks"))
_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))
_PLANT_PROGRESS = "husbandry/plant_seed"
_BREED_PROGRESS = "husbandry/breed_an_animal"
_SLEEP_PROGRESS = "adventure/sleep_in_bed"
_FISH_PROGRESS = "husbandry/fishy_business"


def _has_progress(ex, advancement):
    return advancement in completed_advancements(ex)


def _plank_plan(state, count):
    plan = []
    for item in _PLANKS:
        qty = min(count, state.count(item))
        if qty > 0:
            plan.append((item, qty, "consume"))
            count -= qty
        if not count:
            return tuple(plan)
    return ()


def _block(ex, pos):
    return SkillTerrain(ex, (pos,)).name(pos)


def _cell(pos):
    return tuple(math.floor(axis) for axis in pos)


def _standing_cell(pos):
    x, y, z = pos
    # Match field._support_cells: feet on paths/slabs can be in the support voxel.
    return math.floor(x), math.floor(y - 0.01) + 1, math.floor(z)


def _above(pos, offset=1):
    return pos[0], pos[1] + offset, pos[2]


def _neighbors(pos, radius=1):
    return [(pos[0] + dx * radius, pos[1], pos[2] + dz * radius) for dx, dz in _SIDES]


def _center(pos):
    return pos[0] + 0.5, pos[1], pos[2] + 0.5


def _on_ground(status):
    return (status.get("ready") is True and status.get("alive") is True
            and status.get("on_ground") is True
            and not any(status.get(key) for key in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle")))


def _require_ready(status):
    if status.get("ready") is not True or status.get("alive") is not True:
        raise Replan("世界区块和实体加载尚未就绪或角色未存活（not_ready），请稍后重试")


_PASSABLE = AIR | PASSABLE_COVER


def _standing_floor(ex, pos, *, terrain=None):
    if terrain is None:
        terrain = SkillTerrain(ex, standing_cells((pos,)))
    floor = terrain.name(_above(pos, -1))
    if ((floor not in _SUPPORT and not is_standable_top(floor))
            or terrain.geometry_name(pos) not in _PASSABLE
            or terrain.geometry_name(_above(pos)) not in _PASSABLE):
        return None
    if floor == "moss_block":
        card_hit("C-944", "苔藓块承重且脚位和头位净空，可作生存交互站位")
    return floor


def _can_reach(source, target, reach):
    return eye_to_point_dist(source, target) <= reach


def _stand_for(ex, status, target=None, reach=4, clear=None, *, block_pos=None, max_distance=16):
    """仅使用目标周围已复核的整格站位。实际交互触达阈值待实测。"""
    if not _on_ground(status):
        return None
    aim = block_center(block_pos) if block_pos is not None else target
    current = status["pos"]
    here = _standing_cell(current)
    in_reach = _can_reach(status, aim, reach)
    cell = _cell(block_pos if block_pos is not None else aim)
    sneaking = status.get("sneaking")
    offsets = (0, 1, -1)
    candidates = [_above(p, dy) for p in _neighbors(cell) for dy in offsets]
    candidates.sort(key=lambda pos: (offsets.index(pos[1] - cell[1]), math.dist(current, _center(pos))))
    terrain = SkillTerrain(ex, standing_cells((here, *candidates) if in_reach else candidates))
    if (
        in_reach
        and (floor := _standing_floor(ex, here, terrain=terrain))
        and (block_pos is None or can_see_block(ex, status, block_pos, passable=_PASSABLE))
        and (clear is None or clear(current))
    ):
        if terrain.used_section:
            card_hit("C-489", "生存交互从区块段核验当前站位")
        if floor not in _SUPPORT:
            card_hit("C-1100", "新增承重表面使当前站位可用于交互")
        return tuple(current)
    for pos in candidates:
        spot = _center(pos)
        candidate = {"pos": spot, "sneaking": sneaking}
        if (
            math.dist(current, spot) <= max_distance
            and _can_reach(candidate, aim, reach)
            and (floor := _standing_floor(ex, pos, terrain=terrain))
            and (block_pos is None or can_see_block(ex, candidate, block_pos, passable=_PASSABLE))
            and (clear is None or clear(spot))
        ):
            if terrain.used_section:
                card_hit("C-489", "生存交互从区块段筛选备选站位")
            if pos[1] == cell[1] - 1:
                card_hit("C-944", "选中低一格且眼距及视线合格的交互站位")
            if floor not in _SUPPORT:
                card_hit("C-1100", "选中有新增承重表面的交互站位")
            return spot
    return None


def _approach(ex, state, status, stand, target=None, reach=4, *, block_pos=None, avoid_recent_stalls=False):
    aim = block_center(block_pos) if block_pos is not None else target
    if tuple(status["pos"]) != tuple(stand):
        status = yield from move_local(
            ex, state, stand, require_move=True, avoid_recent_stalls=avoid_recent_stalls,
        )
    fresh = state.refresh_status(ex.client, max_age_s=0)
    if (
        fresh.get("dimension") != status.get("dimension")
        or not _on_ground(fresh)
        or not _can_reach(fresh, aim, reach)
        or not _standing_floor(ex, _standing_cell(fresh["pos"]))
        or (block_pos is not None and not can_see_block(ex, fresh, block_pos, passable=_PASSABLE))
    ):
        raise Replan("到点后未确认脚下支撑和交互距离，请换可达位置")
    return fresh


def _site_missing(message, predicate, radius, limit, *, wake="chunk_moved"):
    return EnvBlocked(message, missing_predicate=predicate,
                      searched_volume=f"半径 {radius} 格内最多 {limit} 个候选", wake_on=wake)
