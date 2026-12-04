"""Read-only target gates shared by the axolotl skills and goal selector."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import Replan
from .buried_landmark import cached_cave_blocks, cached_cave_hit_direct
from .items import bare
from .landmark_nav import cave_landmark_blocked
from .night_shelter import safe_for_night_work
from .sightline import block_center, feet_pos

_CAVE = "lush_caves"
AXOLOTL_LANDMARKS = ("axolotl", _CAVE)
AXOLOTL_HUNT_RADIUS = 48
AXOLOTL_RELEASE_RADIUS = 16


def live_axolotl(row: dict) -> bool:
    hp = row.get("health")
    return (bare(row.get("name")) == "axolotl" and row.get("alive") is not False
            and not (isinstance(hp, (int, float)) and hp <= 0))


def _nearby_live_axolotl(state, status, memo, radius: float) -> bool:
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    scope = state.world_scope()
    return any(
        live_axolotl(row) and math.dist(origin, row["pos"]) <= radius
        and not memo.is_blocked(row["pos"], dimension=scope[0], category="landmark")
        and cached_cave_hit_direct(state, status, row["pos"], entity=True)
        for row in memo.recent_objective_entities(scope, max_age_s=50)
    )


def axolotl_capture_blocked(state, status, memo, radius: int, *, require_anchor: bool = False) -> str:
    if _nearby_live_axolotl(state, status, memo, radius):
        return ""
    return cave_landmark_blocked(state, status, memo, _CAVE, kinds=AXOLOTL_LANDMARKS,
                                 max_horizontal=48 if require_anchor else math.inf, require_anchor=require_anchor)


def axolotl_hunt_blocked(state, status, memo) -> str:
    if not safe_for_night_work(state, status, clear_dist=8, min_hp=10):
        return "协助美西螈需要安全站位、生命至少 10 且 8 格内无敌怪"
    try:
        origin = feet_pos(status)
    except Replan:
        return "缺少当前位置，无法确认美西螈或繁茂洞穴在近场"
    dim = state.world_scope()[0]
    if _nearby_live_axolotl(state, status, memo, AXOLOTL_HUNT_RADIUS) or (state.count("axolotl_bucket") and (
        cached_cave_blocks(state, status, memo, ("water",), AXOLOTL_RELEASE_RADIUS)
        or any(math.dist(origin, block_center(water.pos)) <= AXOLOTL_RELEASE_RADIUS
               and not memo.is_blocked(water.pos, dimension=dim, category="landmark")
               and cached_cave_hit_direct(state, status, water.pos)
               for water in memo.query("water", dimension=dim))
    )):
        if status.get("health", 20) < 14:
            card_hit("C-972", "生命 10–13 时放行近场活体美西螈或可就地释放的美西螈桶")
        return ""
    return cave_landmark_blocked(state, status, memo, _CAVE, kinds=AXOLOTL_LANDMARKS,
                                 max_distance=AXOLOTL_HUNT_RADIUS, require_anchor=True)
