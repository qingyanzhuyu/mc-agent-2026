"""Shared, observation-only start gate for the axolotl assistance goal and skill."""
from __future__ import annotations

import math

from ..runtime import Replan
from .buried_landmark import access_route, buried_access_retry_remaining, is_buried
from .items import STONE_OR_BETTER_PICKS, bare
from .landmark_nav import _landmark_region
from .night_shelter import safe_for_night_work
from .sightline import block_cell, block_center, feet_pos
from .voxel_cache import voxel_cache_for

_CAVE = "lush_caves"
_RADIUS = 48
_RELEASE_RADIUS = 16  # AssistAxolotlHunt searches for water only within this range.


def axolotl_hunt_blocked(state, status, memo) -> str:
    if not safe_for_night_work(state, status, clear_dist=8, min_hp=14):
        return "协助美西螈需要安全站位、生命至少 14 且 8 格内无敌怪"
    try:
        origin = feet_pos(status)
    except Replan:
        return "缺少当前位置，无法确认美西螈或繁茂洞穴在近场"
    scope = state.world_scope()
    dim = scope[0]
    for row in memo.recent_objective_entities(scope, max_age_s=50):
        health, pos = row.get("health"), row["pos"]
        if (bare(row.get("name")) == "axolotl" and row.get("alive") is not False
                and not (isinstance(health, (int, float)) and health <= 0)
                and math.dist(origin, pos) <= _RADIUS and not is_buried(_CAVE, status, block_cell(pos))
                and not memo.is_blocked(pos, dimension=dim, category="landmark")):
            return ""
    if state.count("axolotl_bucket") and (
        voxel_cache_for(state).observed_positions(
            ("water",), dimension=dim, origin=origin, radius=_RELEASE_RADIUS, after=-math.inf,
        )
        or any(math.dist(origin, block_center(water.pos)) <= _RELEASE_RADIUS
               for water in memo.query("water", dimension=dim))
    ):
        return ""
    key, chunk = _landmark_region(state, status, _CAVE)
    if not memo.is_region_blocked(key, chunk):
        for cell in memo.biome_or_landmark_positions(_CAVE, dimension=dim):
            if (math.dist(origin, block_center(cell)) > _RADIUS
                    or memo.is_blocked(cell, dimension=dim, category="landmark")):
                continue
            if not is_buried(_CAVE, status, cell):
                return ""
            # A deep anchor is not a direct walking target. Preserve charted access and safe excavation.
            if dim != "overworld" or status.get("on_ground") is not True or state.safety_intent:
                continue
            if buried_access_retry_remaining(state, dim, _CAVE, cell) > 0:
                continue
            if (any(state.count(pick) for pick in STONE_OR_BETTER_PICKS)
                    or access_route(state, block_cell(origin), _CAVE, cell) is not None):
                return ""
    return "48 格内未见可达美西螈或可用繁茂洞穴地标，且无可就地释放的美西螈桶"
