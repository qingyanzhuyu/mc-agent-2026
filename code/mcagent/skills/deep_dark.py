"""Bounded deep-dark side trips from a known mine; every walked tread is reversible."""
from __future__ import annotations

import math
from collections import deque
from time import monotonic, sleep
from weakref import WeakSet

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import rec
from .buried_landmark import (
    CAVE_ENTRY_MIN_HP, DEFAULT_BURIED_MIN_HP, blocked_access, buried_access_retry_remaining, cached_cave_blocks,
    filter_cave_targets,
)
from .combat_materials import carried_sword
from .field import place_block, scan_blocks, scan_entities
from .interaction import _clear_posture
from .items import AIR, SOLID_SUPPORT, STONE_OR_BETTER_PICKS, bare, standing_cells
from .landmark_nav import (
    _cave_entry_blocker, cave_landmark_blocked, goto_known_landmark_or_biome, landmark_route_cooling,
    select_landmark_anchor,
)
from .mine_return import is_in_known_mine, recorded_workings
from .mine_shaft import _dig_and_record, horizontal_step, safe_horizontal_cell
from .mining import (
    MineStepUnsafe, _cut_allowed_picks, _prepare_cut_pick, dry_footing, matches_fluid, mine_step, safe_mine_column,
)
from .mining_terrain import mining_blocks
from .night_shelter import covered_landmark_mine, mine_side_trip_seals, safe_for_night_work
from .observations import observe_block
from .sightline import (
    block_cell, block_center, can_reach_block, cardinal_neighbors, eye_pos, eye_to_block_dist, eye_to_point_dist,
    feet_pos, offset_cell, ray_clear_to_point,
)
from .surface_return import is_underground, return_pending
from .t_common import pick_melee
from .tunnel_seal import protected_tunnel_seal
from .world_memo import SCULK_LANDMARKS, memo_for

SENSOR, CATALYST, SHRIEKER = "sculk_sensor", "sculk_catalyst", "sculk_shrieker"
AVOID_GOAL, KILL_GOAL = "avoid_vibration", "kill_mob_near_sculk_catalyst"
GOALS = frozenset((AVOID_GOAL, KILL_GOAL))
DIAMOND_DETOUR_GOALS = frozenset(("mine_diamond", "shiny_gear", "prep_diamond_pickaxe"))
DETOUR_RADIUS = 40
DETOUR_HEIGHT = 20
SENSORS = (SENSOR, "calibrated_sculk_sensor")
_FOLLOWERS = ("zombie", "zombie_villager", "husk", "skeleton", "stray", "bogged", "spider", "cave_spider")
_XP_ANIMALS = frozenset(("chicken", "cod", "cow", "glow_squid", "pig", "rabbit", "salmon", "sheep",
                         "squid", "tropical_fish"))
_ROCK = SOLID_SUPPORT - {"diamond_ore", "deepslate_diamond_ore"}
_FLOOR = SOLID_SUPPORT | {"sculk", "bedrock"}
_SEAL = ("cobbled_deepslate", "cobblestone", "dirt", "stone", "deepslate")
_ALARMED = WeakSet()
_QUIET = 8
_CROUCH = 16.5  # Start by 16 blocks, including the half-block vertical center offset.
_CUT_HOSTILE_BUFFER = 8
_LANDMARK_APPROACH_RANGE = 96
_DETOUR_STEPS = 2
_DETOUR_EXTRA_RANGE = 2.5


class _Alarm(Replan):
    pass


class _NoRoute(Replan):
    pass


def _stand(cell):
    return cell[0] + 0.5, float(cell[1]), cell[2] + 0.5


def _distance(pos, cell):
    # Sculk radii are game-event ranges, not interaction/eye reach.
    return math.dist(pos, block_center(cell))


def _nearby(origin, cell, radius, *, height=16):
    return abs(origin[1] - cell[1]) <= height and math.hypot(origin[0] - cell[0], origin[2] - cell[2]) <= radius


def latch_alarm(state, st, events=()):
    if state in _ALARMED:
        return True
    if (bare((st.get("nearest_hostile") or {}).get("name")) == "warden"
            or any(bare(e.get("name")) == "darkness" for e in st.get("effects") or ())
            or any(e.get("type") in ("shriek", "sculk_shriek", "warden")
                   or (e.get("type") == "effect_start" and bare(e.get("name")) == "darkness")
                   for e in events)):
        _record_alarm(state)
        return True
    return False


def _record_alarm(state):
    if state not in _ALARMED:
        _ALARMED.add(state)
        card_hit("C-1601", "深暗之域放弃：warden/尖啸")


def mining_context(state, st, memo):
    if state.world_scope()[0] != "overworld" or not st.get("pos"):
        return False
    if state.deep_dark_mining_goal in DIAMOND_DETOUR_GOALS:
        if st["pos"][1] < 0 or is_underground(state):
            return True
    if state.is_in_sealed_shelter():
        return False  # Existing covered work is not a mining detour.
    if is_in_known_mine(state, st["pos"], recorded_only=True):
        return True
    camp = memo.get_diamond_camp(dimension="overworld")
    if not camp:
        return False
    here = block_cell(st["pos"])
    return (here == tuple(camp["pos"]) or any(here == tuple(c) for c in camp["tunnel"])
            or any(here == tuple(c) for c in camp["route"][1:]))


def _detour_lead(state, st, memo, mode):
    origin = feet_pos(st)
    groups = ((CATALYST,),) if mode == KILL_GOAL else (SENSORS, (CATALYST, "deep_dark"))
    # Prefer a concrete sensor to a biome/catalyst clue when both are in band.
    for group in groups:
        cells = (cell for kind in group for cell in memo.landmarks(kind, dimension="overworld")
                 if _nearby(origin, cell, DETOUR_RADIUS, height=DETOUR_HEIGHT)
                 and not memo.is_blocked(cell, dimension="overworld", category="landmark")
                 and (kind != "deep_dark" or not buried_access_retry_remaining(
                     state, "overworld", kind, cell,
                 )))
        if (cell := min(cells, key=lambda c: _distance(origin, c), default=None)) is not None:
            return cell
    return None


def mining_detour_target(state, st, memo, mode):
    if latch_alarm(state, st, tuple(state.events)) or not mining_context(state, st, memo):
        return None
    if (not _dry_status(st) or state.safety_intent or state.get_active_escape()
            or state.in_safe_mode or return_pending(state) or state.is_in_sealed_shelter()
            or ((seal := protected_tunnel_seal(state)) is not None and block_cell(st["pos"]) == seal.stance)
            or st.get("health", 0) < 14 or st.get("food", 0) < 10
            or state.inventory_dirty or not carried_sword(state)):
        return None
    if any(_distance(st["pos"], cell) < 10 for cell in memo.landmarks(SHRIEKER, dimension="overworld")):
        return None
    return _detour_lead(state, st, memo, mode)


def _camp_retreat(state, memo, here):
    """Only continue past the departure tread on a contiguous, recorded camp route."""
    camp = memo.get_diamond_camp(dimension="overworld")
    if not camp:
        return ()
    home = tuple(camp["pos"])
    routes = (tuple(map(tuple, camp["tunnel"])), tuple(map(tuple, camp["route"])),
              tuple(recorded_workings(state, here)))
    edges = {}
    for route in routes:
        for a, b in zip(route, route[1:]):
            if abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1 and abs(a[1] - b[1]) <= 1:
                edges.setdefault(a, []).append(b)
                edges.setdefault(b, []).append(a)
    queue = deque((here,))
    parent = {here: None}
    while queue:
        cell = queue.popleft()
        if cell == home:
            path = []
            while cell != here:
                path.append(cell)
                cell = parent[cell]
            return tuple(reversed(path))
        for neighbor in edges.get(cell, ()):
            if neighbor not in parent:
                parent[neighbor] = cell
                queue.append(neighbor)
    return ()


def covered_avoid_ready(state):
    st = state.st
    return (("minecraft:story/mine_diamond" in state.completed_advancements
             or (not state.inventory_dirty and state.count("diamond") > 0))
            and covered_landmark_mine(state, st) and not state.safety_intent
            and safe_for_night_work(state, st, clear_dist=12.0))


def entry_block(state, *, allow_covered=False):
    if latch_alarm(state, state.st, tuple(state.events)):
        return "本段深暗之域已因监守者迹象封锁"
    if state.in_safe_mode or return_pending(state):
        return "避难或返表期间不进入深暗之域"
    covered = allow_covered and covered_avoid_ready(state)
    min_hp = DEFAULT_BURIED_MIN_HP if covered or is_underground(state) else CAVE_ENTRY_MIN_HP
    if state.hp < min_hp:
        if min_hp == CAVE_ENTRY_MIN_HP and state.hp >= DEFAULT_BURIED_MIN_HP:
            card_hit("C-972", "地表深暗之域在扫描和导航前拦截不足 14 点生命")
        return f"深暗之域需要至少 {min_hp:g} 点生命"
    if state.is_in_sealed_shelter() and not covered:
        return "避难或返表期间不进入深暗之域"
    return ""


def deep_dark_approach_anchor(state, st, memo):
    """Select a live approach anchor independently of the local sculk height band."""
    if landmark_route_cooling(state, st, "deep_dark", memo):
        return None
    dim = state.world_scope()[0]
    cooling = {cell for cell in memo.biome_or_landmark_positions("deep_dark", dimension=dim)
               if buried_access_retry_remaining(state, dim, "deep_dark", cell)}
    anchor = select_landmark_anchor(state, st, "deep_dark", max_distance=_LANDMARK_APPROACH_RANGE,
                                    cave_kind="deep_dark", excluded=cooling, memo=memo)
    return anchor[1] if anchor is not None else None


def deep_dark_target_blocked(state, st, memo, mode, radius, *, require_anchor=False):
    avoid = mode == AVOID_GOAL
    if reason := entry_block(state, allow_covered=avoid):
        return reason
    if mining_context(state, st, memo):
        if mining_detour_target(state, st, memo, mode) is None:
            return "矿道顺路深暗之域未满足距离、前置或安全门槛"
        return ""
    if is_underground(state) or (avoid and covered_avoid_ready(state)):
        if mode == KILL_GOAL and not underground_catalyst_ready(state, radius):
            return "地下未发现近场催发体和可引导的敌怪"
        return ""
    if cached_cave_blocks(state, st, memo, SENSORS if avoid else (CATALYST,), radius):
        return ""
    if avoid and (anchor := deep_dark_approach_anchor(state, st, memo)) is not None:
        return cave_landmark_blocked(state, st, memo, "deep_dark", only_anchor=anchor)
    return cave_landmark_blocked(state, st, memo, "deep_dark", max_horizontal=48 if require_anchor else math.inf,
                                 require_anchor=require_anchor)


def _dry_status(st):
    return (st.get("ready") is True and st.get("alive") is not False and st.get("on_ground") is True
            and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")))


def _scan_sculk(ex, state, radius):
    scan = scan_blocks(ex, state, SCULK_LANDMARKS, radius=radius, limit=32, verify=False)
    if not scan["ready"]:
        raise Replan("深暗之域方块扫描未就绪")
    return scan["blocks"]


class _Trip:
    def __init__(self, ex, state, *, mode, protected, cut_allowed, deadline, detour=False):
        self.ex, self.state, self.mode = ex, state, mode
        self.detour = detour
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.home = block_cell(state.pos)
        self.route = [self.home]
        self.visited = {self.home}
        self.detour_steps = 0
        self.protected = set(protected)
        self.cut_allowed = cut_allowed
        self.entry = None
        self.pending = None
        self.mouth = None
        self.sneaking = False
        self.seq = state.last_seq
        self.until = min(monotonic() + 95, deadline)
        self.sensors, self.shriekers = set(), set()
        self.mob = None
        self.followed = False
        self.missed_follow = 0

    def status(self):
        st = self.state.refresh_status(self.ex.client, max_age_s=0)
        if (self.state.world_scope() != self.scope or self.ex._preempt_epoch != self.epoch
                or not _dry_status(st)):
            raise Replan("深暗之域路线失去干地或被安全抢占")
        return st

    def poll(self, radius=18):
        st = self.status()
        events = self.ex.client.events(since=self.seq, limit=100)
        self.seq = events.get("last_seq", self.seq)
        if latch_alarm(self.state, st, events.get("events") or ()):
            raise _Alarm("黑暗效果、尖啸或监守者")
        types = ("warden",)
        if self.mode == KILL_GOAL:
            types = ("warden", "hostile", *_XP_ANIMALS) if self.detour else ("warden", *_FOLLOWERS)
        mobs = scan_entities(self.ex, self.state, types, radius=32)
        if not mobs["ready"] or events.get("has_more"):
            raise _NoRoute("深暗之域危险观测未完整")
        if any(bare(e.get("name")) == "warden" for e in mobs["entities"]):
            raise _Alarm("发现监守者")
        hits = _scan_sculk(self.ex, self.state, radius)
        for h in hits:
            name, cell = h["name"], tuple(h["pos"])
            if name in SENSORS:
                self.sensors.add(cell)
            elif name == SHRIEKER:
                self.shriekers.add(cell)
                if _distance(feet_pos(st), cell) <= 18:
                    block = observe_block(self.ex, cell, force=True)
                    if str((block.get("properties") or {}).get("shrieking")).lower() == "true":
                        raise _Alarm("观测到尖啸体正在尖啸")
        st = self.status()
        if self.state.hp < DEFAULT_BURIED_MIN_HP or self.state.get_recent_hurt():
            raise _NoRoute("深暗之域失去安全血量或受到伤害")
        return st, hits, mobs["entities"]


    def in_band(self, cell):
        if self.detour:
            return _nearby(self.home, cell, DETOUR_RADIUS, height=DETOUR_HEIGHT)
        return _nearby(self.home, cell, 48)

    def clear_shriekers(self, *points):
        return not self.detour or all(_distance(point, cell) >= 10 for cell in self.shriekers for point in points)

    def clear_step(self, start, end, *, retreat=False):
        if not self.detour:
            return True
        a, b = _stand(start), _stand(end)
        delta = tuple(y - x for x, y in zip(a, b))
        length_sq = sum(d * d for d in delta)
        for cell in self.shriekers:
            center = block_center(cell)
            t = sum((c - x) * d for c, x, d in zip(center, a, delta)) / length_sq if length_sq else 0
            if retreat and t <= 0:  # A newly exposed shrieker can put us inside the buffer.
                continue             # On retreat only, a strictly outward tread can get us out.
            nearest = tuple(x + min(1, max(0, t)) * d for x, d in zip(a, delta))
            if math.dist(nearest, center) < 10:
                return False
        return True
    def quiet(self, *points):
        return any(_distance(p, block) <= _QUIET
                   for block in self.sensors | self.shriekers for p in points)

    def sneak(self):
        if not self.sneaking:
            self.sneaking = True  # finally also cleans up an uncertain posture receipt.
            result = self.ex.posture(sneak=True)
            yield rec("posture", result, sneak=True)
            if result.get("sneaking") is not True:
                raise Replan("深暗之域未确认进入潜行")

    def walkable(self, start, end, *, retreat=False):
        if ((not retreat and not self.in_band(end)) or not self.clear_step(start, end, retreat=retreat)
                or not dry_footing(self.ex, end, _FLOOR)):
            return False
        if start[1] == end[1]:
            return True
        # Existing stair only: both directions need the lower column's third block.
        low = min((start, end), key=lambda c: c[1])
        return bare(observe_block(self.ex, offset_cell(low, 2), force=True).get("name")) in AIR

    def walk(self, cell, *, retreat=False):
        st = self.status()
        here = block_cell(st["pos"])
        if abs(here[0] - cell[0]) + abs(here[2] - cell[2]) > 1 or abs(here[1] - cell[1]) > 1:
            raise Replan("深暗之域撤离拒绝未走过的跳步")
        if cell == here:
            return
        if not self.walkable(here, cell, retreat=retreat):
            raise _NoRoute("深暗之域已核验的干地路线发生变化")
        if self.sneaking and st.get("sneaking") is not True:
            raise Replan("深暗之域移动前潜行姿态丢失")
        dest = list(_stand(cell))
        receipt = self.ex.move_to(pos=dest, rng=0, timeout=4, retries=0, stop_on=("hurt", "death"))
        yield rec("move_to", receipt, pos=dest)
        after = self.status()
        if (receipt.get("interrupted_by") or block_cell(after["pos"]) != cell
                or not dry_footing(self.ex, cell, _FLOOR)):
            raise Replan("深暗之域未确认安全到达相邻脚格")

    def detour_step(self, here, target, gap, *, pos, follower):
        remaining = _DETOUR_STEPS - self.detour_steps
        if not remaining:
            return None
        # Look for a dry same-level exit back to forward progress, but take only
        # the first tread so the next step gets fresh footing and danger checks.
        frontier = [(here, None)]
        seen = set()
        for depth in range(remaining + 1):
            next_frontier = []
            for start, first in frontier:
                clearance = math.dist(pos if first is None else _stand(start), follower) if follower else 0
                for cell in cardinal_neighbors(start):
                    if cell in self.visited or cell in seen:
                        continue
                    stand = _stand(cell)
                    distance = _distance(stand, target)
                    forward = distance < gap
                    if (distance > gap + _DETOUR_EXTRA_RANGE or (depth == remaining and not forward)
                            or (first is None and forward)
                            or (follower and math.dist(stand, follower) < clearance)
                            or not self.walkable(start, cell)):
                        continue
                    if forward:
                        return first
                    seen.add(cell)
                    next_frontier.append((cell, first or cell))
            frontier = next_frontier
            if not frontier:
                break
        return None

    def advance(self, st, target, *, lure=False):
        here = block_cell(st["pos"])
        directions = (*cardinal_neighbors(here),
                      *(cardinal_neighbors(here, dy=1) if target[1] > here[1] else
                        cardinal_neighbors(here, dy=-1) if target[1] < here[1] else ()))
        gap = _distance(_stand(here), target)
        options = sorted(
            (c for c in directions if c not in self.visited and self.in_band(c)
             and self.clear_step(here, c) and _distance(_stand(c), target) < gap),
            key=lambda c: _distance(_stand(c), target),
        )
        for cell in options:
            if lure and math.dist(_stand(cell), self.mob["pos"]) < math.dist(feet_pos(st), self.mob["pos"]):
                continue
            if self.needs_sneak(_stand(cell)):
                yield from self.sneak()
            self.pending = cell
            if self.walkable(here, cell):
                yield from self.walk(cell)
            else:
                try:
                    if cell[1] != here[1]:
                        if not (yield from self.step_vertical(st, cell)):
                            continue
                        card_hit("C-1072", f"切出可逆{'下' if cell[1] < here[1] else '上'}阶并走到目标脚格")
                    elif self.cut(st, cell):
                        if self.mouth is None:
                            self.mouth = cell
                        yield from horizontal_step(self.ex, self.state, cell, solid=_ROCK, avoid_caves=False,
                                                   plug_caves=False, before_action=self.before_cut)
                    else:
                        continue
                except MineStepUnsafe as exc:
                    if exc.stage != "cut" or block_cell(self.status()["pos"]) != here:
                        raise
                    continue
            self.detour_steps = 0
            break
        else:
            cell = self.detour_step(here, target, gap, pos=feet_pos(st),
                                    follower=self.mob["pos"] if lure else None)
            if cell is None:
                raise _NoRoute("没有更靠近深暗之域的干燥同层巷道或可逆台阶")
            yield from self.sneak()
            self.pending = cell
            yield from self.walk(cell)
            card_hit("C-1207", "直进受阻，潜行绕过已核验的干燥侧格")
            self.detour_steps += 1
        self.route.append(cell)
        self.pending = None
        if self.entry is None:
            self.entry = cell
        self.visited.add(cell)

    def may_cut(self, st, mobs=()):
        distance = (st.get("nearest_hostile") or {}).get("dist")
        return ((distance is None or distance >= _CUT_HOSTILE_BUFFER)
                and (self.mob is None or math.dist(feet_pos(st), self.mob["pos"]) >= _CUT_HOSTILE_BUFFER)
                and all(math.dist(feet_pos(st), e["pos"]) >= _CUT_HOSTILE_BUFFER
                        for e in mobs if e.get("type") == "hostile"))

    def cut(self, st, cell):
        head = offset_cell(cell, 1)
        return (self.may_cut(st)
                and not {cell, head, offset_cell(cell, -1)} & self.protected
                and self.clear_shriekers(block_center(cell), block_center(head))
                and not self.quiet(_stand(self.route[-1]), _stand(cell), block_center(cell), block_center(head))
                and (self.cut_allowed is None or self.cut_allowed())
                and sum(self.state.count(b) for b in _SEAL) >= 2
                and safe_horizontal_cell(self.ex, cell, solid=_ROCK, force=True, require_observed=True))

    def step_vertical(self, st, cell):
        here = block_cell(st["pos"])
        down = cell[1] < here[1]
        if abs(cell[1] - here[1]) != 1 or abs(cell[0] - here[0]) + abs(cell[2] - here[2]) != 1:
            return False
        # The lower tread needs three clear cells, and the upper tread needs two.
        cuts = ((offset_cell(cell, 2), offset_cell(cell, 1), cell) if down else
                (offset_cell(here, 2), cell, offset_cell(cell, 1)))
        if (not self.may_cut(st) or any(c in self.protected for c in (*cuts, offset_cell(cell, -1)))
                or not self.clear_shriekers(*(block_center(c) for c in cuts))
                or self.quiet(feet_pos(st), _stand(cell), *(block_center(c) for c in cuts))
                or (self.cut_allowed is not None and not self.cut_allowed())
                or not dry_footing(self.ex, here, _FLOOR)):
            return False
        if down:
            if not safe_mine_column(self.ex, cell, solid=_ROCK, force=True):
                return False
            yield from mine_step(self.ex, self.state, cell, solid=_ROCK, collect_ores=(),
                                 plug_caves=False, before_action=self.before_cut, strict=True)
            if not self.walkable(cell, here):
                raise _NoRoute("深暗之域下阶后原路不再可逆")
            return True

        def safe_ascent():
            # Check the roof and wet faces around both the lower arch and the upper tread.
            return (safe_mine_column(self.ex, here, solid=_FLOOR, force=True)
                    and safe_horizontal_cell(self.ex, cell, solid=_ROCK, force=True, require_observed=True))

        if not safe_ascent():
            return False
        for target in cuts:
            name = bare(observe_block(self.ex, target, force=True).get("name"))
            if name in AIR:
                continue
            if name not in _ROCK:
                return False
            self.state.refresh_inventory(self.ex.client)
            picks = _cut_allowed_picks(self.state, name, target, STONE_OR_BETTER_PICKS, st)
            tool, _ = yield from _prepare_cut_pick(self.ex, self.state, name, picks, guarded=True)
            st = self.before_cut(st, target)
            block = observe_block(self.ex, target, force=True)
            if (bare(block.get("name")) != name or block.get("diggable") is False
                    or matches_fluid(block) or not safe_ascent()
                    or not can_reach_block(self.ex, st, target, reject_waterlogged=True)):
                return False
            error = yield from _dig_and_record(self.ex, self.state, list(target), collect=False,
                                               dim=self.scope[0], tool=tool, guarded_picks=picks)
            if error is not None or bare(observe_block(self.ex, target, force=True).get("name")) not in AIR:
                raise MineStepUnsafe("cut", f"深暗之域上阶开凿 {target} 后未确认净空")

        self.before_cut(st, None)
        if not safe_ascent() or not self.walkable(cell, here):
            return False
        yield from self.walk(cell)
        return True

    def needs_sneak(self, point):
        return any(_distance(point, s) <= _CROUCH for s in self.sensors | self.shriekers)

    def before_cut(self, _st, cell):
        st, _, mobs = self.poll()
        if monotonic() >= self.until or block_cell(st["pos"]) != self.route[-1]:
            raise _NoRoute("深暗之域开凿达到时间预算或站位变化")
        if self.sneaking and st.get("sneaking") is not True:
            raise Replan("深暗之域开凿前潜行姿态丢失")
        if not self.clear_step(self.route[-1], self.pending):
            raise _NoRoute("开凿发现尖啸体，停止靠近")
        if cell is None:
            if not self.sneaking and self.needs_sneak(_stand(self.pending)):
                raise _NoRoute("新露出的幽匿已进入潜行范围，停止开凿")
            return st
        if (not self.may_cut(st, mobs) or self.quiet(feet_pos(st), block_center(cell), _stand(self.pending))
                or not self.clear_shriekers(block_center(cell))
                or (self.cut_allowed is not None and not self.cut_allowed())):
            raise _NoRoute("贴近幽匿或需要保留原矿道耐久，停止开凿")
        return st

    def sensor_steps(self, st, target):
        here = block_cell(st["pos"])
        choices = tuple((a, b) for a in cardinal_neighbors(here) for b in cardinal_neighbors(a)
                        if b != here and self.clear_step(here, a) and self.clear_step(a, b)
                        and all(_distance(_stand(c), target) <= _QUIET and self.in_band(c) for c in (a, b)))
        if not choices:
            return ()
        blocks = mining_blocks(self.ex, standing_cells({c for path in choices for c in path}), force=True)
        return next((path for path in sorted(choices, key=lambda p: _distance(_stand(p[-1]), target))
                     if all(dry_footing(self.ex, c, _FLOOR, blocks=blocks) for c in path)), ())

    def find_follower(self, st, entities):
        for mob in sorted(entities, key=lambda e: math.dist(feet_pos(st), e["pos"])):
            pos = mob["pos"]
            if (mob.get("type") == "hostile" and bare(mob.get("name")) in _FOLLOWERS
                    and abs(pos[1] - st["pos"][1]) < 2 and math.dist(feet_pos(st), pos) <= 10
                    and ray_clear_to_point(self.ex, eye_pos(st), (pos[0], pos[1] + 0.8, pos[2]))):
                return mob
        return None

    def can_hit(self, st, target, mob):
        pos = mob["pos"]
        aim = pos[0], pos[1] + 0.8, pos[2]
        return (_distance(pos, target) <= _QUIET and self.clear_shriekers(pos) and eye_to_point_dist(st, aim) <= 3
                and ray_clear_to_point(self.ex, eye_pos(st), aim))

    def local_catalyst_target(self, st, target, mobs):
        # Attack hostiles first for the shared advancement. Never lure a passive mob.
        return min((m for m in mobs if (
                    (m.get("type") == "hostile" and bare(m.get("name")) not in ("warden", "creeper"))
                    or bare(m.get("name")) in _XP_ANIMALS) and self.can_hit(st, target, m)),
                   key=lambda m: (m.get("type") != "hostile", math.dist(st["pos"], m["pos"])), default=None)

    def explore(self, target, radius):
        weapon = (carried_sword(self.state) if self.detour else pick_melee(self.state)) if self.mode == KILL_GOAL else None
        if self.mode == KILL_GOAL and weapon is None:
            raise _NoRoute("顺手催发体击杀需要近战武器")
        strikes, waits = 0, 0
        for index in range(65):
            if monotonic() >= self.until:
                break
            st, hits, mobs = self.poll(radius if not index else 18)
            pos = feet_pos(st)
            if self.detour and (not self.clear_shriekers(pos) or st.get("sneaking") is not True):
                raise _NoRoute("尖啸体十格内或潜行丢失，沿原路撤离")
            if self.needs_sneak(pos):
                yield from self.sneak()
            if self.mode == AVOID_GOAL:
                seen = [tuple(h["pos"]) for h in hits if h["name"] in SENSORS and (
                    _nearby(self.home, h["pos"], DETOUR_RADIUS, height=DETOUR_HEIGHT + _QUIET)
                    if self.detour else _nearby(self.home, h["pos"], radius)
                )]
                if seen:
                    target = min(seen, key=lambda c: _distance(pos, c))
                if seen and _distance(pos, target) <= _QUIET:
                    steps = self.sensor_steps(st, target)
                    if not steps:
                        raise _NoRoute("感测体 8 格内没有两格连续安全潜行地面")
                    if self.detour:
                        card_hit("C-1601", "深暗之域顺路：潜行避声")
                    for cell in steps:
                        self.pending = cell
                        yield from self.walk(cell)
                        self.route.append(cell)
                        self.pending = None
                        self.poll()
                    card_hit("C-990", "潜行经过幽匿感测体")
                    return
            else:
                catalyst_seen = any(h["name"] == CATALYST and tuple(h["pos"]) == target for h in hits)
                local = self.local_catalyst_target(st, target, mobs) if self.detour and catalyst_seen else None
                if self.mob is None:
                    if local is None:
                        self.mob = self.find_follower(st, mobs)
                    if self.mob is None and not self.detour:
                        raise _NoRoute("没有同层直通的跟随敌怪，不去寻找催发体")
                elif local is None:
                    fresh = next((e for e in mobs if e["id"] == self.mob["id"]), None)
                    if fresh is None or math.dist(pos, fresh["pos"]) > 12:
                        raise _NoRoute("失去正在引向催发体的敌怪")
                    moved = math.dist(self.mob["pos"], fresh["pos"]) >= 0.25
                    if moved and math.dist(self.mob["pos"], pos) > math.dist(fresh["pos"], pos):
                        self.followed = True
                        self.missed_follow = 0
                    else:
                        self.missed_follow += 1
                    self.mob = fresh
                attack_target = local
                if (attack_target is None and catalyst_seen and self.followed and self.mob is not None
                        and self.can_hit(st, target, self.mob)):
                    attack_target = self.mob
                if attack_target is not None:
                    if self.detour and strikes == 0:
                        card_hit("C-1601", "深暗之域顺路：催发体旁击杀")
                    result = self.ex.attack(attack_target["id"], timeout_ms=850, max_hits=1, chase=False,
                                            weapon=weapon, stop_on=("hurt", "death"))
                    yield rec("attack", result, entity_id=attack_target["id"])
                    strikes += 1
                    if result.get("killed") is True:
                        card_hit("C-990", "引怪到催发体旁击杀")
                        self.poll()
                        return
                    if strikes < 6 and not result.get("interrupted_by"):
                        sleep(0.65 if weapon.endswith("_sword") else 1.25)
                        continue
                    raise _NoRoute("催发体守点击杀中断或挥击次数用尽")
                if self.missed_follow >= 2:
                    sleep(0.25)
                    if self.missed_follow >= 4:
                        raise _NoRoute("敌怪没有跟随撤步")
                    continue
                if (self.followed or self.detour) and _distance(pos, target) <= 6:
                    if waits >= (12 if self.detour else 3):
                        raise _NoRoute("敌怪未进入催发体旁的挥击距离")
                    waits += 1
                    sleep(0.25)
                    continue
            if target is None:
                raise _NoRoute("附近没有同层深暗之域锚点")
            yield from self.advance(st, target, lure=self.mode == KILL_GOAL and self.mob is not None)
            if index == 0 and is_underground(self.state):
                card_hit("C-990", "从矿道水平摸向深暗之域")
        raise _NoRoute("深暗之域巷道达到步数或时间预算")

    def retreat(self, *, watch=False):
        st = self.status()
        here = block_cell(st["pos"])
        if self.pending == here and self.route[-1] != here:
            self.route.append(here)
        self.pending = None
        if here not in self.route:
            raise Replan("深暗之域撤离时不在已走过的巷道内")
        # A sensor pass can re-use an outbound tread. Take the latest occurrence.
        last = len(self.route) - 1 - self.route[::-1].index(here)
        del self.route[last + 1:]
        if self.detour and self.sneaking and st.get("sneaking") is not True and len(self.route) > 1:
            self.sneaking = False
            yield from self.sneak()
        while len(self.route) > 1:
            yield from self.walk(self.route[-2], retreat=True)
            self.route.pop()
            if watch:
                self.poll()

    def seal(self):
        # Prefer the cut we made, never overwrite the mine trail or make an in-range vibration.
        start = self.route[0]
        for cell in dict.fromkeys(c for c in (self.mouth, self.entry) if c is not None):
            if cell[1] != start[1] or math.dist(cell, start) != 1:
                continue
            cells = cell, offset_cell(cell, 1)
            if (set(cells) & self.protected or self.quiet(_stand(start), *(block_center(c) for c in cells))
                    or not self.clear_shriekers(_stand(start), *(block_center(c) for c in cells))):
                continue
            blocks = mining_blocks(self.ex, cells, force=True)
            for c in cells:
                if bare((blocks.get(c) or {}).get("name")) not in AIR:
                    continue
                self.state.refresh_inventory(self.ex.client)
                item = next((name for name in _SEAL if self.state.count(name)), None)
                if item is None:
                    raise Replan("已撤离深暗之域，但没有干燥封口方块")
                yield from place_block(self.ex, self.state, item, c, check_status=lambda _: self.status())
            return
        raise Replan("已撤离深暗之域，但原巷没有安全封口点")


def _candidate(state, kind, radius):
    origin = feet_pos(state.st)
    memo = memo_for(state)
    dim = state.world_scope()[0]
    cells = memo.landmarks(kind, dimension=dim)
    if kind == SENSOR:
        cells += memo.landmarks(CATALYST, dimension=dim)
        # A cooled biome hint must not mask an available approach farther out.
        cells.extend(c for c in memo.landmarks("deep_dark", dimension=dim)
                     if _nearby(origin, c, radius)
                     and not memo.is_blocked(c, dimension=dim, category="landmark")
                     and not buried_access_retry_remaining(state, dim, "deep_dark", c))
    return min((c for c in cells if _nearby(origin, c, radius)
                and (kind != CATALYST or _distance(origin, c) <= radius)),
               key=lambda c: _distance(origin, c), default=None)


def underground_catalyst_ready(state, radius):
    hostile = state.st.get("nearest_hostile") or {}
    distance = hostile.get("dist")
    return (bare(hostile.get("name")) in _FOLLOWERS and isinstance(distance, (int, float))
            and 0 <= distance <= 10 and _candidate(state, CATALYST, min(radius, 24)) is not None)


def underground_trip(ex, state, mode, *, radius, protected=(), cut_allowed=None, deadline=math.inf, detour=False):
    state.refresh_status(ex.client, max_age_s=0)
    if reason := entry_block(state, allow_covered=mode == AVOID_GOAL):
        raise Replan(reason)
    memo = memo_for(state)
    if detour and (target := mining_detour_target(state, state.st, memo, mode)) is None:
        raise Replan("矿道顺路深暗之域已失去近场条件")
    if state.hp < 14:
        card_hit("C-1079", "深暗之域支线按十血门槛从当前站位出发")
    if detour:
        radius = DETOUR_RADIUS
    else:
        radius = min(radius, 48 if mode == AVOID_GOAL else 24)
        hits = _scan_sculk(ex, state, radius)
        surface = mode == AVOID_GOAL and not is_underground(state) and not covered_avoid_ready(state)
        if surface:
            # An exposed sensor behind the cave roof is not a local walking target.
            direct = filter_cave_targets(ex, state.st, "deep_dark", [h for h in hits if h["name"] in SENSORS])
            target = min((tuple(h["pos"]) for h in direct), key=lambda c: _distance(state.pos, c), default=None)
        else:
            target = _candidate(state, SENSOR if mode == AVOID_GOAL else CATALYST, radius)
    if (not detour and target is None and mode == AVOID_GOAL and not protected and not state.is_in_sealed_shelter()
            and (anchor := deep_dark_approach_anchor(state, state.st, memo)) is not None):
        # The shared access route owns approach excavation. The local trip still honors cut_allowed.
        if surface and (reason := _cave_entry_blocker(state, state.st, state.world_scope()[0])):
            raise blocked_access("deep_dark", reason, route_failed=False, target=anchor)
        if eye_to_block_dist(state.st, anchor) > radius:
            card_hit("C-1207", "近场无幽匿目标，启用 96 格深暗地标导航")
        if surface or cut_allowed is not None:
            card_hit("C-1265", "近场无幽匿目标，允许地表或禁支巷开凿时经 96 格内地标切入")
        if (yield from goto_known_landmark_or_biome(
            ex, state, "deep_dark", max_distance=_LANDMARK_APPROACH_RANGE, only_anchor=anchor,
            allow_excavate=True, strict_cave_entry=surface,
        )):
            card_hit("C-1184", "近场无深暗目标，经共用地下通路抵达后复扫")
            _scan_sculk(ex, state, radius)
            target = _candidate(state, SENSOR, radius)
    if target is None:
        raise EnvBlocked("附近无已观察的深暗之域目标", missing_predicate="deep_dark_near_mine",
                         searched_volume=f"水平 {radius} 格、上下 16 格", wake_on="chunk_moved")
    exit_cells = (offset_cell(cell, dy) for cell in recorded_workings(state, state.pos) for dy in (-1, 0, 1, 2))
    protected = (*protected, *mine_side_trip_seals(state, state.st))
    trip = _Trip(ex, state, mode=mode, protected=(*protected, *exit_cells), cut_allowed=cut_allowed,
                 deadline=deadline, detour=detour)
    trip.sensors.update(c for kind in SENSORS for c in memo.landmarks(kind, dimension=trip.scope[0]))
    trip.shriekers.update(memo.landmarks(SHRIEKER, dimension=trip.scope[0]))
    try:
        try:
            if detour:
                yield from trip.sneak()
            yield from trip.explore(target, radius)
            yield from trip.retreat(watch=True)
        except Replan as exc:
            if isinstance(exc, _Alarm):
                _record_alarm(state)
                card_hit("C-990", "深暗之域见监守者迹象即撤")
                yield from trip.sneak()
            yield from trip.retreat()
            if isinstance(exc, _Alarm):
                if detour:
                    for cell in _camp_retreat(state, memo, trip.home):
                        yield from trip.walk(cell, retreat=True)
                else:
                    yield from trip.seal()
                raise Replan(f"深暗之域已撤：{exc}") from exc
            raise
    finally:
        if trip.sneaking:
            _clear_posture(ex, state, sneak=False)


def observe_mine_sculk(ex, state):
    # Mining only records leads. The goal queue owns detours and their stop-loss ledger.
    if not latch_alarm(state, state.st, tuple(state.events)):
        _scan_sculk(ex, state, 48)
