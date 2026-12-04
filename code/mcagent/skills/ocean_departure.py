"""Depart a verified ocean islet and find a wooded shore."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Replan
from .base import Skill, failure, rec
from .block_table import BLOCK_TABLE
from .escape import bypassed_ocean_bank
from .items import AIR, bare, is_clear_space, is_safe_solid_floor, standing_cells
from .nav_control import _sweep, is_water_block
from .night_shelter import is_night_shelter_window
from .ocean_surface import SEA_SURFACE_Y, deep_ocean_surface_keys
from .recipes import BOAT_PLANKS
from .registry import register
from .sightline import block_cell, eye_to_block_dist, point3
from .world_memo import ALL_LOG_BLOCKS, memo_for

_DIAG = math.sqrt(0.5)
_DIRECTIONS = ((0, -1), (_DIAG, -_DIAG), (1, 0), (_DIAG, _DIAG),
               (0, 1), (-_DIAG, _DIAG), (-1, 0), (-_DIAG, -_DIAG))
_LABELS = ("北", "东北", "东", "东南", "南", "西南", "西", "西北")
_QUARTER_TURNS = (0, 2, 4, 6)
_LOGS = tuple(name for name in BLOCK_TABLE if name.endswith("_log"))
_TREES = (*_LOGS, *(name for name in BLOCK_TABLE if name.endswith("_leaves")))
_ISLET_RESOURCES = (*_TREES, *(name for name in BLOCK_TABLE if name.endswith("_ore")))
_SOIL = ("grass_block", "dirt", "podzol")
_SAND = ("sand",)
_SAND_CUE_MIN, _SANDBAR_EXIT_REACH = 24, 12
_WOOD = (*_LOGS, *BOAT_PLANKS.values(), "warped_planks", "crimson_planks", "wooden_pickaxe",
         "wooden_axe", "wooden_sword", "wooden_shovel", "wooden_hoe")
_RECOVERY_SCAN_RADIUS = 24
_RECOVERY_COLLAR_RADIUS = 5
_ISLET_RING = tuple((dx, dz) for dx in range(-8, 9) for dz in range(-8, 9) if 4 <= dx * dx + dz * dz <= 64)
_DRIFT_RADIUS = 18
_ISLET_MAX_FOOT_Y = 70
_OPEN = AIR - {"void_air"}
_SEA_ICE = ("ice", "packed_ice", "blue_ice")
_ICE_RING = _OPEN | {*_SEA_ICE, "snow"}
_MAX_S, _MAX_DISTANCE, _LEG_MIN = 360, 600, 160
_MIN_DISPLACEMENT, _RETRY_RADIUS, _RETRY_S = 3.0, 4.0, 120.0
_REPEAT_WINDOW_S, _REPEAT_LIMIT = 60.0, 5
_MISS_CODES = {"path_not_found", "stalled", "timeout", "unreachable", "unreachable_recent"}
_STOP = ("hurt", "death")
_SEA_HOSTILES = ("drowned", "skeleton", "zombie", "phantom")
_THREAT_CLEARANCE = 5.0
_DODGE_MS, _DODGE_PATH_DELAY = 1200, 16


def _horizontal_distance(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _search_scope(state):
    return state.world_scope(), state.st.get("server")


class OceanDepartureBlocked(EnvBlocked):
    def __init__(self, reason, scope, origin, now):
        super().__init__(reason, missing_predicate="ocean_departure_progress",
                         searched_volume="离岛起点水平 4 格内", wake_on="cooldown", retry_after_s=_RETRY_S)
        self.scope = scope
        self.origin = origin
        self.retry_at = now + _RETRY_S

    def expired(self):
        return time.monotonic() >= self.retry_at

    def covers(self, state, status):
        pos = _position(status)
        return _search_scope(state) == self.scope and (pos is None or self.near(pos))

    def near(self, pos):
        return _horizontal_distance(self.origin, pos) <= _RETRY_RADIUS


@dataclass
class _Search:
    scope: tuple
    used: set[int] = field(default_factory=set)
    heading: int | None = None
    previous: int | None = None
    progress: float = 0.0
    departed: bool = False
    probe: tuple | None = None
    sandbar: tuple[float, float, float] | None = None
    failed_leads: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    attempts: deque[tuple[float, tuple[float, float, float]]] = field(default_factory=deque)
    pauses: deque[OceanDepartureBlocked] = field(default_factory=deque)

    def pause(self, reason, pos, now):
        error = OceanDepartureBlocked(reason, self.scope, pos, now)
        self.pauses.append(error)
        return error

    def cooling(self, pos):
        while self.pauses and self.pauses[0].expired():
            self.pauses.popleft()
        return any(pause.near(pos) for pause in self.pauses)

    def prune_attempts(self, now):
        while self.attempts and now - self.attempts[0][0] > _REPEAT_WINDOW_S:
            self.attempts.popleft()

    def excluded(self, pos):
        # Recompute bearings from the current position: a retreat can put the
        # same blocked shore in a different compass sector on the next scan.
        return self.used | {_sector(pos, lead) for lead in self.failed_leads.values()
                            if math.hypot(lead[0] - pos[0], lead[2] - pos[2]) <= 128}

    def finish_leg(self):
        self.used.add(self.heading)
        self.previous, self.heading = self.heading, None
        self.progress = 0.0


_searches = WeakKeyDictionary()


def _search(state):
    scope = _search_scope(state)
    search = _searches.get(state)
    if search is None or search.scope != scope:
        search = _searches[state] = _Search(scope)
    return search


def _wet(st):
    return st.get("in_water") or st.get("submerged")


def _position(st):
    try:
        return point3(st.get("pos"))
    except Replan:
        return None


def _rows(client, types, radius, limit=1):
    return client.find_blocks(types=types, radius=radius, limit=limit)["blocks"]


def _floor(name):
    info = BLOCK_TABLE.get(name)
    return info is not None and info.collision == "block" and not info.fluid and is_safe_solid_floor(name)


def _standable(names, cell):
    x, y, z = cell
    return (_floor(names.get((x, y - 1, z))) and is_clear_space(names.get(cell))
            and is_clear_space(names.get((x, y + 1, z))))


def _near_wet_foothold(view, x, z, recovery):
    if recovery:
        # A reconnect can leave us in the water beside a raised rock ledge.
        nearby = [(x + dx, h, z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
                  for h in range(SEA_SURFACE_Y + 1, _ISLET_MAX_FOOT_Y + 1)]
        names = view.prefetch_names(standing_cells(nearby))
        return any(_standable(names, cell) for cell in nearby)
    nearby = [(x + dx, SEA_SURFACE_Y + dy, z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
              for dy in (-1, 0, 1)]
    names = view.prefetch_names(nearby)
    return any(h == SEA_SURFACE_Y and _floor(name) and is_water_block(names.get((a, h - 1, b)))
               and names.get((a, h + 1, b)) in _OPEN for (a, h, b), name in names.items())


def _islet(view, pos, *, wet, recovery=False):
    x, fy, z = block_cell(pos)
    if wet and not _near_wet_foothold(view, x, z, recovery):
        return False
    y = SEA_SURFACE_Y if wet or recovery else min(fy - 1, SEA_SURFACE_Y)
    outer = [(x + dx, y, z + dz) for dx, dz in _ISLET_RING]
    footing = (x, fy - 1, z)
    names = view.prefetch_names((*outer, *((a, h - 1, c) for a, h, c in outer), footing))
    base = names.get(footing)
    water = [(a, c) for a, h, c in outer if is_water_block(names.get((a, h, c))) or
             names.get((a, h, c)) in _OPEN and is_water_block(names.get((a, h - 1, c)))]
    if recovery:
        # Water in several directions alone does not rule out a narrow spit.
        if len(water) * 10 < len(outer) * 9:
            return False
        collar = [(a, y + 1, c) for a, _, c in outer if max(abs(a - x), abs(c - z)) == _RECOVERY_COLLAR_RADIUS]
        if not {(a, c) for a, _, c in collar}.issubset(water):
            return False
        above = view.prefetch_names(collar)
        if not all(above.get(cell) in _OPEN for cell in collar):
            return False
    elif (sum(names.get(cell) in _OPEN or is_water_block(names.get(cell)) for cell in outer) <= len(outer) / 2
          or not all(any((a - x) * dx + (c - z) * dz >= 3 for a, c in water)
                     for dx, dz in _DIRECTIONS[::2])):
        # Three wet directions also occur at a continuous coastline.
        if wet or base not in _SEA_ICE or not _floor(base):
            return False
        below = view.prefetch_names((x, fy - dy, z) for dy in (2, 3, 4)).values()
        # An ice-only ring can identify thick sea ice, but not ice over observed solid land.
        if not any(map(is_water_block, below)) and (
            any(name not in _ICE_RING for name in below)
            or not all((name := names.get(cell)) in _ICE_RING or is_water_block(name) for cell in outer)
        ):
            return False
        try:
            if _rows(view._client, _LOGS, 64):
                return False
        except ApiError as err:
            if err.kind == FATAL:
                raise
            return False
        card_hit("C-551", "开水环不足，确认无林浮冰起点并放行离岛")
        return True
    return wet or _floor(base)


def _water_backed_ice_patch(view, pos):
    x, fy, z = block_cell(pos)
    y = fy - 1
    if not SEA_SURFACE_Y - 1 <= y <= SEA_SURFACE_Y:
        return False
    floor, below = (x, y, z), (x, y - 1, z)
    names = view.prefetch_names((floor, below))
    if names.get(floor) not in _SEA_ICE or not is_water_block(names.get(below)):
        return False
    # The open-water collar cannot recognize a continuous frozen surface.
    # Require the same coverage at the ice layer; unknown and dry land do not count.
    names = view.prefetch_names((x + dx, y, z + dz) for dx, dz in _ISLET_RING)
    frozen_or_wet = sum(name in _SEA_ICE or is_water_block(name) for name in names.values())
    return frozen_or_wet * 10 >= len(_ISLET_RING) * 9


def _islet_resources_clear(client, *, types=_ISLET_RESOURCES, radius=_RECOVERY_SCAN_RADIUS):
    try:
        result = client.find_blocks(types=types, radius=radius, limit=250)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False
    rows = result["blocks"]
    # Exposed seabed ore or submerged logs do not make the dry islet resourceful.
    if result["total"] > len(rows) or any((p := _position(row)) is None or p[1] >= SEA_SURFACE_Y for row in rows):
        return False
    if rows:
        card_hit("C-732", "仅发现水线下的资源，不再阻止孤台离岛")
    return True


def _open_water(view, cols):
    names = view.prefetch_names((x, y, z) for x, z in cols for y in (SEA_SURFACE_Y - 1, SEA_SURFACE_Y))
    return all(is_water_block(names.get((x, SEA_SURFACE_Y - 1, z)))
               and (names.get((x, SEA_SURFACE_Y, z)) in _OPEN
                    or is_water_block(names.get((x, SEA_SURFACE_Y, z)))) for x, z in cols)


def _isolated_waterline_log(view, x, z):
    # A trunk through the waterline with a verified open-water collar can be a
    # wreck mast, not evidence of land. Leave unobserved columns undecided.
    stem = ((x, SEA_SURFACE_Y - 1, z), (x, SEA_SURFACE_Y, z))
    names = view.prefetch_names(stem)
    return all(names.get(cell) in _LOGS for cell in stem) and _open_water(
        view, tuple((x + dx, z + dz) for dx in range(-2, 3) for dz in range(-2, 3) if dx or dz),
    )


def _drifted_islet(view, pos, spawn):
    x, _, z = block_cell(pos)
    if not _open_water(view, ((x + dx * _RECOVERY_COLLAR_RADIUS, z + dz * _RECOVERY_COLLAR_RADIUS)
                              for dx, dz in _DIRECTIONS[::2])):
        return False
    # Prioritize the observed spawn chunk; it is a search hint, not terrain proof.
    chunks = {(spawn[0] >> 4, spawn[2] >> 4): []} if spawn else {}
    for dx in range(-_DRIFT_RADIUS, _DRIFT_RADIUS + 1):
        for dz in range(-_DRIFT_RADIUS, _DRIFT_RADIUS + 1):
            if dx * dx + dz * dz <= _DRIFT_RADIUS ** 2:
                a, b = x + dx, z + dz
                chunks.setdefault((a >> 4, b >> 4), []).append((a, b))
    # Check the waterline across chunks before spending the remaining section budget above it.
    for floor_y in (SEA_SURFACE_Y, SEA_SURFACE_Y + 1):
        for cols in chunks.values():
            if floor_y == SEA_SURFACE_Y:
                surface = view.prefetch_names((a, floor_y, b) for a, b in cols)
                cols = [(a, b) for (a, _, b), name in surface.items() if _floor(name)]
                if not cols:
                    continue
            names = view.prefetch_names((a, h, b) for a, b in cols
                                        for h in range(floor_y, _ISLET_MAX_FOOT_Y + 2))
            if any(_standable(names, cell) and _islet(view, cell, wet=False, recovery=True)
                   for cell in names if floor_y < cell[1] <= _ISLET_MAX_FOOT_Y):
                return True
    return False


def _sandbar_exits(view, pos):
    x, y, z = block_cell(pos)
    footing = (x, y - 1, z)
    if view.prefetch_names((footing,)).get(footing) not in ("sand", "red_sand"):
        return ()
    exits = tuple(i for i, (dx, dz) in enumerate(_DIRECTIONS)
                  if _open_water(view, _sweep((pos[0] + dx * _SANDBAR_EXIT_REACH, pos[1],
                                              pos[2] + dz * _SANDBAR_EXIT_REACH)))
                  and _lane(view, pos, dx, dz, _SANDBAR_EXIT_REACH))
    # The terrain observer owns the same read-only client as the Executor.
    return exits if len(exits) >= 2 and not _rows(view._client, _LOGS, 64) else ()


def _landed(view, pos):
    x, y, z = block_cell(pos)
    cell = (x, y, z)
    adjacent = [(x + dx, y + dy, z + dz) for dx, dz in _DIRECTIONS[::2] for dy in (0, -1, 1)]
    names = view.prefetch_names(standing_cells((cell, *adjacent)))
    return _standable(names, cell) and any(_standable(names, p) for p in adjacent)


def _bearing(dx, dz):
    return round(math.atan2(dx, -dz) / (math.pi / 4)) % 8


def _sector(pos, target):
    return _bearing(target[0] - pos[0], target[2] - pos[2])


def _cues(client, view, st, pos, excluded, *, sections, sandbar=None):
    sandbar_sector = None
    if sandbar is not None and 2 < math.hypot(sandbar[0] - pos[0], sandbar[2] - pos[2]) <= 128:
        sandbar_sector = _sector(pos, sandbar)
    skipped_sand = False
    isolated_logs = {}

    def afloat(p):
        x, _, z = block_cell(p)
        column = x, z
        if column not in isolated_logs:
            isolated_logs[column] = _isolated_waterline_log(view, x, z)
            if isolated_logs[column]:
                card_hit("C-1090", "水线原木柱四周实测为开水，排除伪林岸航向")
        return isolated_logs[column]

    def eligible(p, *, sand):
        nonlocal skipped_sand
        sector = _sector(pos, p)
        if sector in excluded:
            return False
        distance = math.hypot(p[0] + 0.5 - pos[0], p[2] + 0.5 - pos[2])
        if sand and (distance <= _SAND_CUE_MIN or sector == sandbar_sector):
            if not skipped_sand:
                card_hit("C-521", "跳过近身沙地或刚离开的沙洲扇区")
                skipped_sand = True
            return False
        return distance > 2

    # A typed scan can include seabed. Check for exposed land above the waterline
    # and stop after the first usable tier instead of mixing it with closer sand.
    for types, limit in ((_TREES, 16), (_SOIL, 16), (_SAND, 48)):
        candidates = []
        seabed_soil = False
        for row in _rows(client, types, 128, limit):
            p = _position(row)
            if p is None:
                continue
            if p[1] < SEA_SURFACE_Y:
                seabed_soil |= types == _SOIL
                continue
            if eligible(p, sand=types == _SAND):
                candidates.append(p)
        if sections and seabed_soil:
            card_hit("C-515", "忽略海平面下的泥土，不再误判有岸并取消远游")
        if candidates:
            if types == _TREES:
                candidates.sort(key=lambda p: eye_to_block_dist(st, p))
                best = next((p for p in candidates if not afloat(p)), None)
                if best is None:
                    continue
            else:
                best = min(candidates, key=lambda p: eye_to_block_dist(st, p))
            card_hit("C-521", "分级定向：" + ("林木" if types == _TREES else "草土" if types == _SOIL else "远沙"))
            return best, "近处陆地" if math.dist(pos, best) <= 64 else "远距方块"
    if sections:
        cx, _, cz = (v >> 4 for v in block_cell(pos))
        cells = ((x, SEA_SURFACE_Y, z) for dx, dz in _DIRECTIONS
                 for bx, bz in ((16 * (cx + round(dx * 7)), 16 * (cz + round(dz * 7))),)
                 for x in range(bx, bx + 16) for z in range(bz, bz + 16))
        names = view.prefetch_names(cells)
        candidate = min((p for p, name in names.items() if _floor(name)
                         and eligible(p, sand=name in ("sand", "red_sand"))
                         and (name not in _LOGS or not afloat(p))),
                        key=lambda p: eye_to_block_dist(st, p), default=None)
        if candidate is not None:
            return candidate, "远处区块段"
    return None, "未探方位"


def _lane(view, pos, dx, dz, reach):
    cols = _sweep(pos, dx, dz, reach)
    y = math.floor(pos[1])
    # Read the sea surface first; don't spend section slots on empty sky along the entire lane.
    surface = min(y, SEA_SURFACE_Y)
    names = view.prefetch_names((x, h, z) for x, z in cols for h in (surface - 1, surface))
    dry_or_unknown = [(x, z) for x, z in cols
                      if not (is_water_block(names.get((x, surface - 1, z)))
                              and (names.get((x, surface, z)) in _OPEN
                                   or is_water_block(names.get((x, surface, z)))))]
    if not dry_or_unknown:
        return True

    def passable(x, z):
        return any((is_water_block(names.get((x, h, z))) and
                    (names.get((x, h + 1, z)) in _OPEN or is_water_block(names.get((x, h + 1, z)))))
                   or _standable(names, (x, h, z)) for h in (y, y - 1, y - 2, y + 1, y + 2))

    # Reject nearby cliffs before reading all the dry columns ahead; leave
    # section budget for checking an escape lane on the other side.
    nearest = min(dry_or_unknown, key=lambda p: (p[0] + 0.5 - pos[0]) ** 2 + (p[1] + 0.5 - pos[2]) ** 2)
    x, z = nearest
    names.update(view.prefetch_names((x, h, z) for h in range(y - 3, y + 4)))
    if not passable(x, z):
        return False
    dry_or_unknown.remove(nearest)
    names.update(view.prefetch_names((x, h, z) for x, z in dry_or_unknown for h in range(y - 3, y + 4)))
    return all(passable(x, z) for x, z in dry_or_unknown)


def _clear_up(view, pos):
    y = math.floor(pos[1])
    cells = [(x, h, z) for x, z in _sweep(pos) for h in range(y, y + 4)]
    names = view.prefetch_names(cells)
    return all(names.get(cell) in _OPEN or is_water_block(names.get(cell)) for cell in cells)


def _threats(client):
    threats = []
    for row in client.get_entities(radius=12, types=_SEA_HOSTILES)["entities"]:
        name = bare(row.get("name"))
        if name in _SEA_HOSTILES and (pos := _position(row)) is not None:
            threats.append(pos)
            if name != "drowned":
                card_hit("C-573", "将沿岸骷髅、僵尸或幻翼纳入航线避让")
    return threats


def _avoid_drowned(dx, dz, pos, threats, reach):
    for x, _, z in threats:
        x, z = x - pos[0], z - pos[2]
        dot = x * dx + z * dz
        if dot <= 0:  # The closest point is here; distance increases once we swim.
            continue
        t = min(reach, dot)
        if math.hypot(x - dx * t, z - dz * t) < _THREAT_CLEARANCE:
            return False
    return True


def _route(view, pos, dx, dz, reach, threats, *, offsets=(0, 1, -1, 2, -2), water_end=False, lane=_lane):
    for offset in offsets:
        # Exact quarter turns keep an orthogonal route from rounding toward a close mob.
        sin, north = _DIRECTIONS[offset % 8]
        a, b = -dx * north - dz * sin, dx * sin - dz * north
        if water_end and not _open_water(view, _sweep((pos[0] + reach * a, pos[1], pos[2] + reach * b))):
            continue
        if _avoid_drowned(a, b, pos, threats, reach) and lane(view, pos, a, b, reach):
            if any(math.hypot(x - pos[0], z - pos[2]) < _THREAT_CLEARANCE for x, _, z in threats):
                card_hit("C-573", "放行背离或横穿近身敌怪的已核验航线")
            if offset and threats and not _avoid_drowned(dx, dz, pos, threats, reach):
                card_hit("C-505", "避开溺尸，换到已观测的侧向航线")
            return a, b
    return None


def _dodge_route(view, pos, dx, dz, reach, threats):
    nearest = min(threats, key=lambda p: math.hypot(p[0] - pos[0], p[2] - pos[2]), default=pos)
    tx, tz = nearest[0] - pos[0], nearest[2] - pos[2]

    def rank(route):
        a, b = route
        alignment = a * dx + b * dz
        return alignment < -_DIAG - 1e-9, a * tx + b * tz, -alignment

    water = range(min(math.floor(pos[1]), SEA_SURFACE_Y - 1), SEA_SURFACE_Y)
    surface = range(SEA_SURFACE_Y, SEA_SURFACE_Y + 3)
    heights = range(water.start, surface.stop)
    for a, b in sorted(_DIRECTIONS, key=rank):
        if a * tx + b * tz > 0 or not _avoid_drowned(a, b, pos, threats, reach):
            continue
        cols = _sweep(pos, a, b, reach)
        names = view.prefetch_names((x, y, z) for x, z in cols for y in heights)
        if all(all(is_water_block(names.get((x, y, z))) for y in water)
               and all((name := names.get((x, y, z))) in _OPEN or is_water_block(name) for y in surface)
               for x, z in cols):
            return a, b
    return None


@register
class DepartOceanSpawn(Skill):
    name = "depart_ocean_spawn"
    description = "离开海上孤立落脚点，远游寻找有原木的岸"
    goal = "explore:wooded_shore"
    cooldown_s = 0.0  # Next dispatch continues the search rather than reusing the same route.

    @classmethod
    def blocked(cls, state):
        # Tactical model snapshots intentionally lack a live terrain observer.
        # This is only eligibility; confirmed_block verifies the actual site.
        if state.terrain_view is None and not getattr(state, "_snapshot_has_terrain_view", False):
            return "当前会话无地形观测"
        st = state.st
        if (state.world_scope()[0] != "overworld" or state.inventory_dirty or state.in_safe_mode
                or st.get("ready") is not True or st.get("alive") is False
                or any(st.get(k) for k in ("in_lava", "on_fire", "in_vehicle", "is_sleeping"))
                or (pos := _position(st)) is None):
            return "不是可出发的主世界站位"
        search = _search(state) if state.terrain_view is not None else None
        if search is not None and search.cooling(pos):
            return "离岛水平位移不足，当前落脚点暂缓远游"
        if search is not None and len(search.used) == len(_DIRECTIONS):
            return "本次海上搜索已走完八个方位"
        if _wet(st):
            return "" if (search is not None and search.departed) or SEA_SURFACE_Y - 15 <= pos[1] < 64 else "不在海面附近"
        if st.get("on_ground") is not True or not 60 <= pos[1] <= _ISLET_MAX_FOOT_Y:
            return "未确认海面干地起点"
        if state.night_water_reentry_locked():
            card_hit("C-435", "夜间应急返岸后暂缓主动远游离岛")
            return "夜间应急返岸冷却中，暂缓再次下水"
        return ""

    @classmethod
    def confirmed_block(cls, state, *, allow_islet_recovery=True):
        if reason := cls.blocked(state):
            return reason
        view = state.terrain_view
        reason = "未观测到无林海上落脚点"
        if view is None:
            return reason
        search = _search(state)
        wet = _wet(state.st)
        has_wood = any(state.count(item) for item in _WOOD)
        if search.departed and wet:
            if has_wood:
                card_hit("C-689", "已在海上航行，带木也继续离岛")
            return ""
        recovery = has_wood
        if recovery:
            if not allow_islet_recovery or is_night_shelter_window(state.st):
                return "带木离岛仅用于白天孤岛脱困"
            reason = "未确认海面无资源孤岛"
        pos = point3(state.pos)
        site = block_cell(pos), bool(wet), search.departed, recovery
        now = time.monotonic()
        if search.probe is not None and search.probe[0] == site and now - search.probe[1] < 2:
            return search.probe[2]
        exits = _sandbar_exits(view, pos) if search.departed and not wet and not recovery else ()
        if exits:
            reason = ""
            card_hit("C-521", "已远游且 64 格无原木，确认两向出海后放行沙洲再出发")
        elif _islet(view, pos, wet=wet, recovery=recovery) and (
            not recovery or _islet_resources_clear(view._client)
        ):
            if recovery:
                card_hit("C-689", "确认水环包围的无资源孤岛，允许带木离岛")
            reason = ""
            if wet:
                search.departed = True
                if not recovery:
                    card_hit("C-515", "已观测浮空石台且角色落水，直接接续离岛")
        elif recovery and not wet and _water_backed_ice_patch(view, pos) and _islet_resources_clear(view._client):
            reason = ""
            card_hit("C-1091", "脚下为覆水海冰、近场无地表资源，允许带木离冰寻岸")
        elif wet and (bank := bypassed_ocean_bank(state)) is not None and (
            math.hypot(pos[0] - bank[0] - 0.5, pos[2] - bank[2] - 0.5) <= 16
            and _islet(view, (bank[0] + 0.5, bank[1], bank[2] + 0.5), wet=True, recovery=recovery)
            and (not recovery or _islet_resources_clear(view._client))
        ):
            search.departed = True
            reason = ""
            card_hit("C-566", "应急换岸后已离开浮台近场，沿已验证浮台续接离岛")
            if recovery:
                card_hit("C-689", "带木且应急换岸后仍在孤岛外水域，接续离岛")
        elif (wet and _drifted_islet(view, pos, memo_for(state).get_spawn())
              and _islet_resources_clear(view._client, types=_LOGS, radius=64)
              and (not recovery or _islet_resources_clear(view._client))):
            search.departed = True
            reason = ""
            card_hit("C-732", "落水漂离近场后，重新确认无林孤台并接续离岛")
        search.probe = site, now, reason, exits
        return reason

    @staticmethod
    def repeated_dispatch_block(state):
        search = _search(state)
        now, pos = time.monotonic(), point3(state.pos)
        search.prune_attempts(now)
        if len(search.attempts) < _REPEAT_LIMIT:
            return None
        nearby = [prior for _, prior in search.attempts if _horizontal_distance(prior, pos) <= _RETRY_RADIUS]
        if len(nearby) >= _REPEAT_LIMIT and _horizontal_distance(nearby[-_REPEAT_LIMIT], pos) < _MIN_DISPLACEMENT:
            card_hit("C-1147", "60 秒内同点五次离岛后净位移不足，挂起远游")
            return search.pause("60 秒内同点五次离岛，水平净位移不足 3 格", pos, now)
        return None

    def run(self, ex, state):
        started = time.monotonic()
        start = _position(state.st)
        epoch = ex._preempt_epoch
        direction = "未定"
        traveled, no_progress = 0.0, 0
        reason, cue_kind = "被中断", "续游"
        lead, rescan_at, retry_path_at = None, 24.0, 0.0
        was_dry, exits = False, ()
        pending_hurt = None
        try:
            st = state.refresh_status(ex.client, max_age_s=0)
            start = pos = point3(st.get("pos"))
            search, view = _search(state), state.terrain_view
            if (blocked := self.confirmed_block(state)):
                raise Replan(blocked)
            if (blocked := self.repeated_dispatch_block(state)) is not None:
                raise blocked
            # Count started rounds, not plan probes that may never be executed.
            search.attempts.append((time.monotonic(), start))
            if not _wet(st):
                # Preserve a section slot for the departure footing before the eight distant reads.
                view.prefetch_names(standing_cells((block_cell(pos),)))
            while True:
                if (state.world_scope()[0] != "overworld" or _search(state) is not search or ex._preempt_epoch != epoch
                        or st.get("ready") is not True or st.get("alive") is False or st.get("in_lava")):
                    raise Replan("航行遇险或会话变化")
                dry = st.get("on_ground") is True and not _wet(st)
                if (traveled > 0 and dry and _landed(view, pos)
                        and _rows(ex.client, ALL_LOG_BLOCKS, 32)):
                    if _horizontal_distance(start, pos) < _MIN_DISPLACEMENT:
                        card_hit("C-1147", "近距干岸移动不足 3 格，不算离岛完成")
                        raise search.pause("靠岸但水平净位移不足 3 格", start, time.monotonic())
                    if search.pauses:
                        _searches[state] = _Search(search.scope, pauses=search.pauses)
                    else:
                        _searches.pop(state, None)
                    card_hit("C-505", "站稳宽岸且 32 格内有原木，交回补木")
                    reason = "有原木的干岸已确认，交回补木"
                    return
                if dry and state.night_water_reentry_locked():
                    card_hit("C-435", "离岛航程靠岸后遵守夜间返岸冷却，不再起航")
                    raise Replan("夜间应急返岸冷却中，暂缓再次下水")
                if dry and not was_dry and search.departed:
                    exits = search.probe[3] if not traveled else _sandbar_exits(view, pos)
                    if exits:
                        search.sandbar = pos
                        search.heading = next((i for i in exits if i not in search.used), exits[0])
                        search.progress = 0.0
                        lead = None
                        card_hit("C-521", "改沿已核实的方向离开无树沙洲，记住沙洲位置")
                elif not dry:
                    exits = ()
                was_dry = dry
                if search.heading is None:
                    lead, cue_kind = _cues(ex.client, view, st, pos, search.excluded(pos),
                                          sections=True, sandbar=search.sandbar)
                    if lead is not None:
                        search.heading = _sector(pos, lead)
                        card_hit("C-505", f"用{cue_kind}确定离岛航向")
                        if cue_kind == "近处陆地":
                            card_hit("C-515", "近处露出水面的陆地用于定向，不再拦截出发")
                    else:
                        first = 0 if search.previous is None else (search.previous + 2) % 8
                        search.heading = next(i for parity in (0, 1) for turn in _QUARTER_TURNS
                                              if (i := (first + turn + parity) % 8) not in search.used)
                        card_hit("C-505", "无干岸线索，沿未走过的方位直游")
                heading = search.heading
                if direction == "未定":
                    direction = _LABELS[heading]
                    card_hit("C-505", "确认海上起点或未完成航程，派发离岛远游")
                    ex.log(f"[离岛远游] 派发 起点={start} 方向={direction} 距离=0 停因=未停 ({cue_kind})")
                left = _MAX_DISTANCE - traveled
                if time.monotonic() - started >= _MAX_S - 0.05 or left <= 0.5:
                    if search.progress >= _LEG_MIN:
                        search.finish_leg()
                        card_hit("C-505", "航段预算已用完，记录走过的方向")
                    raise Replan("离岛远游达到 360 秒或 600 格预算")
                surfacing = bool(st.get("submerged"))
                # A pending hurt receipt permits exactly one evasive pulse; another hit hands it back.
                if pending_hurt is not None:
                    ms = min(_DODGE_MS, int((left - 0.15) * 150))
                    route = (_dodge_route(view, pos, dx, dz, ms / 150 + 0.15, _threats(ex.client))
                             if ms >= 50 else None)
                    if route is None:
                        raise Replan("受击后没有已观测的开阔水面退路") from pending_hurt
                    a, b = route
                    op, args = "control", dict(forward=True, jump=True, sprint=True, yaw=math.atan2(-a, -b),
                                               pitch=0, ms=ms, stop_on=_STOP)
                elif surfacing:
                    dx, dz = _DIRECTIONS[heading]
                    keys = deep_ocean_surface_keys(view, pos)
                    if keys is None:
                        if not _clear_up(view, pos):
                            raise Replan("水下无法核验上浮空间")
                        keys = {"jump": True, "ms": 600}
                    if keys.get("forward"):
                        card_hit("C-515", "离岛途中潜水，先横移出顶板再上浮")
                    else:
                        card_hit("C-505", "头部在水下，暂停前游先换气")
                    op, args = "control", dict(keys, stop_on=("death",))
                else:
                    if traveled >= rescan_at and not exits:
                        lead, _ = _cues(ex.client, view, st, pos, search.excluded(pos),
                                       sections=False, sandbar=search.sandbar)
                        rescan_at = traveled + 24
                    dx, dz = _DIRECTIONS[heading]
                    reach = min(_SANDBAR_EXIT_REACH if exits else 24.0, left)
                    if lead is not None:
                        a, b = lead[0] + 0.5 - pos[0], lead[2] + 0.5 - pos[2]
                        if (d := math.hypot(a, b)) > 2:
                            dx, dz = a / d, b / d
                            reach = min(reach, d)
                    threats = _threats(ex.client)
                    route = _route(view, pos, dx, dz, reach, threats) if traveled >= retry_path_at else None
                    if route is not None:
                        a, b = route
                        op, args = "move_to", dict(x=pos[0] + reach * a, z=pos[2] + reach * b,
                                                  rng=1, allow_partial=True, retries=0, stop_on=_STOP)
                    else:
                        # Short, automatically released pulses; verify the whole swept lane before pressing.
                        ms = min(1500, int((left - 0.15) * 150))
                        pulse_reach = ms / 150 + 0.15
                        route = _route(view, pos, dx, dz, pulse_reach, threats) if ms >= 50 else None
                        if route is None and lead is not None and ms >= 50:
                            route = _route(view, pos, dx, dz, pulse_reach, threats,
                                           offsets=(3, -3, 4), water_end=True)
                            if route is not None:
                                search.failed_leads[_sector(pos, lead)] = lead
                                lead = None
                                heading = search.heading = _bearing(*route)
                                search.progress = 0.0
                                card_hit("C-521", "前五向无安全航道，放弃受阻线索并转回已核实的开阔水面")
                        if route is None:
                            search.finish_leg()
                            raise Replan("没有已观测的安全航道")
                        a, b = route
                        op, args = "control", dict(forward=True, jump=True, yaw=math.atan2(-a, -b), pitch=0,
                                                   ms=ms, stop_on=_STOP)
                        if traveled < retry_path_at and no_progress <= 1:
                            card_hit("C-505", "寻路受阻或未移动，改用前进和跳跃短控")
                seconds_left = _MAX_S - (time.monotonic() - started)
                if seconds_left < 0.05:
                    continue
                if ex._preempt_epoch != epoch:
                    raise Replan("离岛动作被安全层抢占")
                if pending_hurt is not None:
                    if state.in_safe_mode or state.hp <= 6 or not _wet(state.st):
                        raise Replan("离岛受击后不再满足续游条件") from pending_hurt
                    card_hit("C-573", "海中首击后沿已核验的开阔水面短控疾游，暂缓寻路")
                if op == "move_to":
                    args["timeout"] = min(6.0, seconds_left)
                else:
                    args["ms"] = min(args["ms"], int(seconds_left * 1000))
                action_error = hurt = None
                try:
                    result = ex.move_to(**args) if op == "move_to" else ex.control(**args)
                except Replan as err:
                    code, extra = failure(err)
                    if code == "interrupted" and extra.get("cause") == "hurt" and not extra.get("dimension_changed"):
                        action_error, hurt = err, extra
                    if ex._preempt_epoch != epoch or (hurt is None and (op != "move_to" or code not in _MISS_CODES)):
                        raise
                    result = None
                    yield rec(op, error_code=code, **args)
                else:
                    if result.get("interrupted_by") == "hurt" and not result.get("dimension_changed"):
                        hurt = result
                    yield rec(op, result, **args)
                st = state.refresh_status(ex.client, max_age_s=0)
                if hurt is not None:
                    cause = action_error or ApiError("interrupted", "航行受击中断", hurt)
                    if (pending_hurt is not None or ex._preempt_epoch != epoch or state.in_safe_mode
                            or not _wet(st) or st.get("health", 20) <= 6 or hurt.get("health", 20) <= 6
                            or st.get("ready") is not True or st.get("alive") is False or st.get("in_lava")
                            or _search(state) is not search):
                        raise Replan("离岛受击，交回安全层") from cause
                    pending_hurt = cause
                after = point3(st.get("pos"))
                if _search(state) is not search:
                    raise Replan("航行被安全层或会话中断")
                mx, mz = after[0] - pos[0], after[2] - pos[2]
                moved = math.hypot(mx, mz)
                progress = moved >= 0.3 or surfacing and (not st.get("submerged") or after[1] - pos[1] >= 0.2)
                traveled += moved
                pos = after
                hx, hz = _DIRECTIONS[heading]
                search.progress += mx * hx + mz * hz
                search.departed |= bool(_wet(st)) or traveled >= 8
                if hurt is not None:
                    retry_path_at = max(retry_path_at, traveled + _DODGE_PATH_DELAY)
                    if progress:
                        no_progress = 0
                    continue
                pending_hurt = None
                if result and (result.get("interrupted_by") or result.get("dimension_changed")):
                    raise Replan("航行被安全层或会话中断")
                if op == "move_to" and (result is None or not progress):
                    retry_path_at = traveled + 24
                no_progress = 0 if progress else no_progress + 1
                if no_progress >= 4:
                    search.finish_leg()
                    raise Replan("当前方位连续无位移")
        except Exception as err:
            reason = str(err)
            raise
        finally:
            ex.log(f"[离岛远游] 结果 起点={start} 方向={direction} 距离={traveled:.1f} 停因={reason}")
