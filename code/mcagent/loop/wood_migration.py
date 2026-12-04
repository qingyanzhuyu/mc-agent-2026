"""Observed forest bearings and short, voluntarily swimmable wood routes."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..client import ApiError, FATAL
from ..runtime import EnvBlocked, Replan, safety_proximity_hostile
from ..skills import nav_control
from ..skills.items import AIR, bare
from ..skills.night_shelter import hostile_clear
from ..skills.sightline import block_cell, point3
from ..skills.terrain_scan import READ_ONLY_TERRAIN_MAX_AGE_S, terrain_blocks
from ..skills.voxel_cache import voxel_cache_for
from ..skills.world_memo import ALL_LOG_BLOCKS, memo_for

_LOG_BIOMES = {
    "oak_log": "forest", "birch_log": "birch_forest", "spruce_log": "taiga", "jungle_log": "jungle",
    "acacia_log": "savanna", "dark_oak_log": "dark_forest", "cherry_log": "cherry_grove",
    "mangrove_log": "mangrove_swamp", "pale_oak_log": "pale_garden",
}
_WOODED_RADAR = frozenset(_LOG_BIOMES.values())
_OPEN = AIR - {"void_air"}
_WATER = ("water", "flowing_water")
_WOOD_WATER_ROUTE = "gather_wood:water"
_SHORT_CROSSING = 16.0
STARTUP_WOOD_RADIUS = 32
STARTUP_WOOD_MIN_LOGS = 20
STARTUP_WOOD_RANGE = 200


def _observed_blocks(found):
    rows = (found or {}).get("blocks")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                try:
                    yield bare(row.get("name")), point3(row.get("pos"))
                except Replan:
                    continue


def wooded_radar(memo, pos, dim):
    return memo.query_unvisited_radar_direction(pos, dimension=dim, kinds=_WOODED_RADAR)


def remembered_wood(memo, pos):
    """Resource cells and wooded fingerprints are bearings, not a route."""
    yield from (entry.pos for entry in memo.query("wood", origin=pos))
    for kind in _WOODED_RADAR:
        yield from memo.landmarks(kind)


def record_barren_failure(state, skill, error):
    predicate = error.missing_predicate
    if state.world_scope()[0] != "overworld":
        return
    if predicate == "food_source":
        if skill.name != "gather_food" or not getattr(error, "local_sources_missing", False):
            return
    elif predicate == "exposed_log":
        if skill.name != "gather_wood":
            return
    elif predicate != "wood_across_water" or skill.name not in ("gather_wood", "scout_island"):
        return
    try:
        pos = point3(state.pos)
    except Replan:
        return
    if memo_for(state).record_barren_evidence(pos, predicate):
        card_hit("C-1149", "同一片海岸确认缺木、缺粮且隔水受阻，登记贫瘠区")


def _log_scan(client, radius, limit, types=ALL_LOG_BLOCKS):
    return _observed_blocks(client.find_blocks(types=list(types), radius=radius, limit=limit))


def startup_wood_logs(client, pos, radius=STARTUP_WOOD_RADIUS):
    from .starter_skills import _is_buried_mineshaft_log

    limit = 64 if radius == STARTUP_WOOD_RADIUS else 256
    return {block_cell(cell) for name, cell in _log_scan(client, radius, limit)
            if name in ALL_LOG_BLOCKS and math.dist(pos, cell) <= radius
            and not _is_buried_mineshaft_log(pos, cell, "overworld", False)}


def _startup_wood_lead(client, memo, pos):
    candidates = []
    for x, y, z in startup_wood_logs(client, pos, 128):
        target = (x + 0.5, y, z + 0.5)
        distance = math.hypot(target[0] - pos[0], target[2] - pos[2])
        if distance <= STARTUP_WOOD_RANGE and not memo.crosses_void_edge(pos, target):
            candidates.append(((x, y, z), distance))
    best = None
    for cell, distance in candidates:
        if distance < 8:
            continue
        density = sum(math.dist(cell, other) <= STARTUP_WOOD_RADIUS for other, _ in candidates)
        if density >= STARTUP_WOOD_MIN_LOGS:
            key = (-density, distance, cell)
            if best is None or key < best:
                best = key
    return None if best is None else best[2]


def _consider_startup_wood(rules, state, memo, *, pos, safe):
    from .goals import IRON_OR_BETTER_PICKS
    from ..skills.items import best_pickaxe

    client = rules.station_client
    if (memo.startup_wood_checked or client is None or state.terrain_view is None
            or state.inventory_dirty or state.world_scope()[0] != "overworld"
            or (spawn := memo.get_spawn()) is None
            or pos is None or math.dist(pos, spawn) > STARTUP_WOOD_RADIUS
            or memo.get_camp() is not None or memo.get_respawn_bed() is not None
            or memo.get_mine_shaft() is not None
            or memo.shelter_works(dimension="overworld", server=state.st.get("server"))
            or best_pickaxe(state) in IRON_OR_BETTER_PICKS
            or "minecraft:story/iron_tools" in rules.completed_advancements
            or not safe(state, state.st)):
        return
    memo.startup_wood_checked = True
    scope = state.world_scope()
    try:
        if len(startup_wood_logs(client, pos)) >= STARTUP_WOOD_MIN_LOGS:
            return
        lead = _startup_wood_lead(client, memo, pos)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return  # Optional site survey; normal opening remains available.
    if lead is not None and scope == state.world_scope():
        memo.startup_wood_plan = pos, lead


def choose_barren_migration(rules, state, *, opening=False):
    from ..skills.barren_migration import RelocateBarrenArea, _position, startup_wood_safe
    from ..planner.skill_choice import meets_verification
    from .policy import PlanDecision

    memo = memo_for(state)
    cls = rules.registry.get(RelocateBarrenArea.name)
    if opening and cls is not None and meets_verification(cls, rules.min_verified):
        _consider_startup_wood(rules, state, memo, pos=_position(state.st), safe=startup_wood_safe)

    if (skill := rules._try_make(RelocateBarrenArea.name, {}, state)) is not None:
        if memo.startup_wood_plan is not None:
            card_hit("C-1168", "开局近处原木不足，派往128格雷达内的密林")
            return PlanDecision(skill, "rule", "开局原木稀疏，迁往已观测的密林",
                                objective_deferred=True, environment_recovery=True)
        card_hit("C-1149", "白天优先继续离开已确认的贫瘠出生区")
        return PlanDecision(skill, "rule", "贫瘠出生区缺木缺粮，优先定向迁往资源岸",
                            objective_deferred=True, environment_recovery=True)
    return None


def scan_distant_wood(ex, state, memo, dim, *, skip_log):
    """Typed §3.3 scan: a log fingerprint is a bearing, not a reachability claim."""
    if bare(dim) != "overworld" or wooded_radar(memo, state.pos, dim) is not None:
        return
    scope = state.world_scope()
    logs = _log_scan(ex.client, 128, 64, _LOG_BIOMES)
    if scope != state.world_scope():
        return
    recorded = False
    for name, pos in logs:
        if skip_log(pos):
            card_hit("C-444", "远距外迁雷达不把深层原木标为林地方向")
            continue
        if kind := _LOG_BIOMES.get(name):
            recorded |= memo.record_landmark(kind, pos, dimension=dim, meta={"radar": True})
    if recorded:
        card_hit("C-435", "64 格无木后用 128 格原木指纹登记外迁方向")


def _daytime(state):
    from .context import is_daytime  # goals imports starter_skills during registration.
    return is_daytime(state)


def remember_night_water(state):
    if _daytime(state) is False:
        state.note_night_water_escape()


def water_entry_locked(state):
    return _daytime(state) is False or state.night_water_reentry_locked()


def can_swim(state, st, *, in_progress=False, retreat=False):
    if (state.in_safe_mode or state.safety_intent or state.active_escape_intent
            or not st.get("ready") or not st.get("alive", True)
            or any(st.get(flag) for flag in ("in_lava", "in_vehicle", "on_fire", "dimension_changing"))):
        return False
    if not retreat and (_daytime(state) is not True or state.night_water_reentry_locked()):
        return False
    if not in_progress and st.get("submerged"):
        return False
    hp, ox = st.get("health"), st.get("oxygen")
    clear_dist = math.nextafter(6.0 if retreat else 12.0, math.inf)
    if not (type(hp) in (int, float) and hp >= (1 if retreat else 14)
            and type(ox) in (int, float) and ox >= (8 if retreat else 12) and hostile_clear(st, clear_dist)):
        return False
    hostile = safety_proximity_hostile(state, st)
    return not hostile or hostile_clear({**st, "nearest_hostile": hostile}, clear_dist)


def wood_across_water_blocked():
    return EnvBlocked(
        "隔水原木路线暂不可用，留在干地或先外迁换岸",
        missing_predicate="wood_across_water", searched_volume="观察到的水面走廊与原木簇",
        wake_on="cell_or_inventory_changed",
    )


def cool_wood_water_route(cache, dim, origin, target):
    tx, _, tz = block_cell(target)
    stance = block_cell(origin)
    # A trunk column is one target; sibling logs in the immediate cluster share the hold.
    for x in range(tx - 2, tx + 3):
        for z in range(tz - 2, tz + 3):
            cache.mark_unreachable(_WOOD_WATER_ROUTE, (x, 0, z), dimension=dim, stance_cell=stance)


def wood_water_route_cooling(cache, dim, origin, target):
    x, _, z = block_cell(target)
    return cache.is_unreachable(_WOOD_WATER_ROUTE, (x, 0, z), dimension=dim, stance_cell=block_cell(origin))


class Waterline:
    """Observed surface water near a stance, not an inference from altitude."""

    def __init__(self, ex, state, dim, *, radius=64):
        self.ex, self.cache, self.dim = ex, voxel_cache_for(state), bare(dim)
        self.radius = radius
        self.origin = None
        self.cells = ()
        self.surface = {}

    def near(self, cur):
        if self.dim != "overworld":
            return ()
        if self.origin is None or math.dist(self.origin, cur) >= 2:
            found = self.ex.client.find_blocks(types=["water"], radius=self.radius, limit=500)
            self.origin = tuple(cur)
            self.cells = tuple(block_cell(pos) for name, pos in _observed_blocks(found)
                               if name in _WATER and -2 <= pos[1] - cur[1] <= 1
                               and math.dist(cur, pos) <= self.radius + 1)
            self.surface.clear()
        return self.cells

    def toward(self, cur, target):
        """First observed open water cell between stance and target."""
        dx, dz = target[0] - cur[0], target[2] - cur[2]
        dist = math.hypot(dx, dz)
        if dist <= 0.5:
            return None
        ux, uz = dx / dist, dz / dist
        crossed = []
        for x, y, z in self.near(cur):
            dx, dz = x + 0.5 - cur[0], z + 0.5 - cur[2]
            proj = dx * ux + dz * uz
            if -0.35 <= proj < dist and abs(dx * uz - dz * ux) <= 0.78:
                crossed.append((proj, -y, x, z))
        cells = [(x, -neg_y, z) for _, neg_y, x, z in sorted(crossed)]
        missing = [(x, y + 1, z) for x, y, z in cells if (x, y, z) not in self.surface]
        if missing:
            above = terrain_blocks(
                self.ex.client, missing, cache=self.cache, dimension=self.dim,
                reason="核对隔水路线的开放水面", max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S,
            )
            self.surface.update({(x, y - 1, z): bare(above[x, y, z].get("name")) in _OPEN
                                 for x, y, z in missing})
        return next((p for p in cells if self.surface[p]), None)


def scout_heading(origin, dest) -> int | None:
    """四分扇区，按格而不是瞬时小数坐标判断相邻落点的方向。"""
    dx = math.floor(dest[0]) - math.floor(origin[0])
    dz = math.floor(dest[2]) - math.floor(origin[2])
    if not (dx or dz):
        return None
    if abs(dx) >= abs(dz):
        return 0 if dx > 0 else 1
    return 2 if dz > 0 else 3


def scout_coast(ex, state, waterline, cur, banks, protected_fn):
    """Try one short crossing to an observed low bank. Open ocean is DepartOceanSpawn's job."""
    cache, dim, stance = waterline.cache, waterline.dim, block_cell(cur)

    def permitted(st, *, in_progress=False, retreat=False):
        # The primitive reobserves before launch. Wet is valid only after departure.
        return ((in_progress or not nav_control._wet(st))
                and can_swim(state, st, in_progress=in_progress, retreat=retreat))

    for target in banks:
        if math.hypot(target[0] - cur[0], target[2] - cur[2]) > _SHORT_CROSSING or protected_fn(target):
            continue
        heading = scout_heading(cur, target)
        if heading is None:
            continue
        route = f"scout_coast:{heading}"
        if cache.is_unreachable(route, stance, dimension=dim):
            card_hit("C-709", "出发岸边同一方向仍在冷却，跳过短渡候选")
            continue
        water = waterline.toward(cur, target)
        if water is None or block_cell(target)[1] not in (water[1] + 1, water[1] + 2):
            continue
        if not permitted(state.st):
            card_hit("C-435", "观察到近岸但昼夜、返岸冷却或生存门槛阻止主动下水")
            return None
        landed = yield from nav_control.control_coastal_swim(
            ex, state, target, water[1], permitted=permitted, segments=1,
        )
        if landed is False:
            # Key by launch cell and heading, not by the destination block or rollback position.
            x, y, z = stance
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cache.mark_unreachable(route, (x + dx, y, z + dz), dimension=dim)
            card_hit("C-709", "短渡未登岸，按出发脚格邻域冷却该方向，不要求回到干地")
        return landed
    return None
