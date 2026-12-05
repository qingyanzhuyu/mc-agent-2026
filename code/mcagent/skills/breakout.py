"""Internal breakout routes: dry relocation, landmark approach, and physical unstick."""
from __future__ import annotations

import math
from time import monotonic

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, is_night_shelter_window
from . import nav, nav_control, pillar_descent
from .action_cell_backoff import cell_action_blocked
from .base import Skill, failure, rec
from .block_table import BLOCK_TABLE
from .camp_plan import is_protected_cell
from .items import (
    AIR, bare, best_pickaxe, is_clear_space, is_safe_solid_floor, pick_placeable, standing_cells, total_placeable,
)
from .night_shelter import (
    BURY_MODE, NightShelter, _box_wall_matches, _bury_cells, _bury_full, _bury_stock, _plan_emergency_barehand_bury,
    _in_spawn_column, hostile_clear, safe_for_night_work, shelter_at_stance, shelter_hazard, should_open_shelter,
)
from .observations import fire_landing_blocked
from .recipes import _craft_needs_empty_slot, _ingredient_items, RECIPES, craft_bag_counts, craft_once
from .sightline import block_cell, can_reach_block, feet_pos
from .terrain_scan import WATERLOGGABLE_OR_SNOW_PROPS, has_terrain_view, section_names, terrain_blocks
from .voxel_cache import voxel_cache_for
from .water_low_roof import try_low_roof_exit
from .world_memo import memo_for

_CELL_BUFFER = 3  # Segmented navigation may offset an intermediate waypoint by a block.
_GROUND = nav._HOP_SUPPORT
_GROUND_TYPES = sorted(_GROUND)
_DRY_AIR = AIR - {"void_air"}
_DIRECTIONS = tuple((math.cos(i * math.tau / 12), math.sin(i * math.tau / 12)) for i in range(12))
_HEIGHTS = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8, 10, -10, 12, -12)
_LANDMARK_KINDS = (
    "village", "mine", "mine_shaft", "mine_entrance", "structure", "ruined_portal", "stronghold",
    "pillager_outpost", "trial_chambers", "archaeology", "bee_nest",
)
_LANDMARK_RADIUS = 8
_STOP = ("hurt", "death")
_WATER_SHORE_RADIUS = 5
_WATER_PILLAR_BUDGET = 8


def _center(cell):
    x, y, z = cell
    return x + 0.5, y, z + 0.5


def _horizontal(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


# C-1554: a last-resort route only stops for an observed liquid, fire or the unreadable
# void. Every other qualm is a guess the running action can prove wrong.
_LIQUID_OR_FIRE = frozenset({
    "water", "flowing_water", "bubble_column", "kelp", "kelp_plant", "seagrass", "tall_seagrass",
    "lava", "flowing_lava", "fire", "soul_fire", "campfire", "soul_campfire", "magma_block",
    "powder_snow",
})
_PLAIN_FLOOR_BANNED = _DRY_AIR | _LIQUID_OR_FIRE | {None, "", "occluded"}


def _plain_floor(name: str) -> bool:
    if name in _PLAIN_FLOOR_BANNED or not is_safe_solid_floor(name):
        return False
    info = BLOCK_TABLE.get(name)
    return info is None or info.collision == "block"


def _plain_stance(blocks, cell):
    """Any observed solid floor under clear feet/head; no dry-support whitelist (C-1554)."""
    feet, head, floor = (blocks.get(p, {}) for p in nav._hop_stance(cell))
    if not _plain_floor(bare(floor.get("name"))):
        return False
    if not (is_clear_space(feet) and is_clear_space(head)):
        return False
    return not nav._wet_block(floor) and not any(
        nav._wet_block(b) or bare(b.get("name")) in _LIQUID_OR_FIRE for b in (feet, head)
    )


def _escape_hazard(block) -> bool:
    """Only an observed liquid, fire or void bare floor vetoes one forced step."""
    name = bare(block.get("name")) if isinstance(block, dict) else None
    if name is None:
        return False  # read once more; an unread cell is not evidence of lava
    return name in _LIQUID_OR_FIRE or name == "void_air"


def safety_intent_blocks_breakout(intent) -> bool:
    """Only an explicitly soft intent is advisory; unknown intents still block."""
    return bool(intent) and not (isinstance(intent, dict) and intent.get("severity") == "soft")


def _check_status(state, st, scope):
    current = state.world_scope()
    intent = state.safety_intent
    if ((scope is not None and current != scope) or current[0] != "overworld"
            or not st.get("pos") or not st.get("ready") or not st.get("alive")
            or any(st.get(flag) for flag in ("dimension_changing", "in_lava", "on_fire", "in_vehicle", "is_sleeping"))
            or state.in_safe_mode or safety_intent_blocks_breakout(intent)
            or state.active_escape_intent or state.get_in_wall()):
        raise Replan("突围期间站位或安全状态已变化")
    if intent and scope is None:
        card_hit("C-1404", "仅有 soft 安全意图，突围通过起步安全复核")
    return st


def _fresh(ex, state, scope=None):
    return _check_status(state, state.refresh_status(ex.client, max_age_s=0), scope)


def _dry_landed(st):
    return st.get("on_ground") is True and not (st.get("in_water") or st.get("submerged"))


def _observed_blocks(ex, state, cells, *, reason, **kwargs):
    return terrain_blocks(ex.client, cells, dimension="overworld", cache=voxel_cache_for(state),
                          reason=reason, need_props=WATERLOGGABLE_OR_SNOW_PROPS, opaque=False, **kwargs)


def _dry_at(ex, state, cell):
    blocks = _observed_blocks(ex, state, standing_cells((cell,)), reason="突围复核脚头净空和干燥承重", force=True)
    return nav._dry_stance(blocks, cell, shore=True)


def _plain_at(ex, state, cell):
    blocks = _observed_blocks(ex, state, standing_cells((cell,)), reason="突围复核普通实心落点", force=True)
    return _plain_stance(blocks, cell)


def _clear_bearing(start, dest, points, margin):
    """An origin already inside a buffer may leave it, but not move closer to its center."""
    dx, dz = dest[0] - start[0], dest[2] - start[2]
    length_sq = dx * dx + dz * dz
    if not length_sq:
        return False
    for x, z in points:
        rx, rz = x - start[0], z - start[2]
        projected = max(0, min(1, (rx * dx + rz * dz) / length_sq))
        if (rx - dx) ** 2 + (rz - dz) ** 2 < margin ** 2:
            return False
        if (rx - projected * dx) ** 2 + (rz - projected * dz) ** 2 < min(margin ** 2, rx * rx + rz * rz):
            return False
    return True


def _site_blocked(state, memo, cell):
    return (is_protected_cell(cell) or memo.is_blocked(cell) or
            memo.is_blocked((cell[0], cell[1] - 1, cell[2])) or
            nav.is_hop_cluster_blocked(state, cell, dimension="overworld") or
            cell_action_blocked(state, "move_to", cell))


def _scan_ground(ex, state, origin, radius):
    found = ex.client.find_blocks(types=_GROUND_TYPES, radius=radius, limit=500)
    cache = voxel_cache_for(state)
    cache.ingest_find_blocks(found, client=ex.client)
    return cache.observed_positions(_GROUND, dimension="overworld", origin=origin, radius=radius,
                                    after=monotonic() - 15)


def _section_stances(ex, columns):
    """Probe only sparse columns inside the observed/loaded window; missing names aren't footing."""
    if not columns or not has_terrain_view(ex.client):
        return
    # Try the current height band at every bearing before spending tokens above or below it.
    candidates = tuple((x, y + dy, z) for dy in _HEIGHTS for x, y, z in columns)
    names = section_names(ex.client, standing_cells(candidates), dimension="overworld", max_age_s=15,
                          reason="突围近观测区段内选干燥目标")
    # The palette carries names only; _pick_stance rechecks snow layers and waterlogging.
    for cell in candidates:
        _, head_cell, floor_cell = nav._hop_stance(cell)
        feet = bare(names.get(cell))
        head = bare(names.get(head_cell))
        if (feet == "void_air" or head == "void_air"
                or feet in _LIQUID_OR_FIRE or head in _LIQUID_OR_FIRE
                or not is_clear_space(feet) or not is_clear_space(head)):
            continue
        floor = bare(names.get(floor_cell))
        if not _plain_floor(floor):
            continue
        if feet not in _DRY_AIR or head not in _DRY_AIR or floor not in _GROUND:
            card_hit("C-1580", "区块段预筛保留有可通行覆层或非白名单承重的候选，交落点复核")
        yield cell


def _pick_stance(ex, state, candidates, *, relaxed=False):
    seen = set()
    probed = 0
    fallback = None
    for cell in candidates:
        if cell in seen:
            continue
        seen.add(cell)
        blocks = _observed_blocks(ex, state, standing_cells((cell,)), reason="突围核验计划落点",
                                  max_age_s=15)
        if nav._dry_stance(blocks, cell, shore=True):
            return cell, False
        if relaxed and fallback is None and _plain_stance(blocks, cell):
            fallback = cell
        probed += 1
        if probed == 32:
            break
    if fallback is not None:
        card_hit("C-1554", "突围落点无已观察干地，按实心承重+头顶两格净空放行")
        return fallback, True
    return None, False


def _landmarks(memo, origin):
    by_kind = {kind: set(memo.landmarks(kind)) for kind in _LANDMARK_KINDS}
    by_kind["lava"] = set(memo.lava_candidates(origin=origin))
    for entry in memo.query("structure"):
        by_kind.setdefault(entry.tag or "structure", set()).add(entry.pos)
    if shaft := memo.get_mine_shaft():
        by_kind["mine"].add(tuple(shaft["entry"]))
    by_kind["mine"].update(by_kind.pop("mine_entrance") | by_kind.pop("mine_shaft"))
    candidates = []
    for kind, anchors in by_kind.items():
        if not anchors:
            continue
        developed = memo.landmarks(f"breakout_developed_{kind}")
        cluster = 24 if kind == "village" else 8
        for anchor in anchors:
            dist = math.dist(origin, _center(anchor))
            if (not memo.is_blocked(anchor) and not memo.is_blocked(anchor, category="landmark")
                    and not is_protected_cell(anchor)
                    and not any(math.dist(anchor, old) <= cluster for old in developed)):
                candidates.append((dist, kind, anchor))
    return sorted(candidates)


class BreakoutTravel(Skill):
    """A single observed dry destination. Only exact arrival authorizes releasing old failures."""

    name = "breakout_travel"
    goal = "recovery:breakout_travel"

    def __init__(self, *, minimum=64, maximum=128, edge_margin=16, landmark=False, route_budget_s=90):
        super().__init__()
        self.minimum = minimum
        self.maximum = maximum
        self.edge_margin = edge_margin
        self.landmark = landmark
        self.route_budget_s = route_budget_s
        self.arrived = False
        self.traveled = 0.0
        self.target = None
        self.landmark_target = None
        if landmark:
            self.goal = "recovery:breakout_landmark"

    def _waypoint_filter(self, ex, state, origin):
        # The game only exposes loaded blocks and typed scans are capped at 128 blocks.
        from ..loop.starter_skills import PROTECTED_ZONES

        memo = memo_for(state)
        # Capture known edges at each selection; roadside radar can add evidence between hops.
        edges = [(x + 0.5, z + 0.5) for x, z in memo.void_edges()]
        zones = tuple(PROTECTED_ZONES)

        def allowed(cell):
            dest = _center(cell)
            if _site_blocked(state, memo, cell):
                return False
            return (not fire_landing_blocked(ex, state, cell, "overworld")
                    and _clear_bearing(origin, dest, edges, self.edge_margin + _CELL_BUFFER)
                    and _clear_bearing(origin, dest, zones, 6 + _CELL_BUFFER))

        return allowed

    def _plan(self, ex, state, origin, *, anchor=None):
        memo = memo_for(state)
        visited = memo.visited_grid_cells() if anchor is None else ()
        allowed = self._waypoint_filter(ex, state, origin)
        distance_limit = min(self.maximum, 128)
        base = block_cell(origin)

        def local(cell):
            return 0 < _horizontal(origin, _center(cell)) <= distance_limit and allowed(cell)

        def in_annulus(cell):
            grid = (cell[0] // 32, cell[2] // 32)
            return (_horizontal(origin, _center(cell)) >= self.minimum and grid not in visited
                    and grid != (base[0] // 32, base[2] // 32))

        floors = _scan_ground(ex, state, origin, max(1, math.ceil(distance_limit)))
        observed = {(x, y + 1, z) for x, y, z in floors if abs(y + 1 - base[1]) <= 12}

        if anchor is not None:
            # The fingerprint can be on a roof, underground, or in lava. Never move onto it blindly.
            ax, ay, az = anchor
            columns = ((ax, ay, az), (ax - 2, ay, az), (ax + 2, ay, az),
                       (ax, ay, az - 2), (ax, ay, az + 2), (ax, base[1], az))
            cells = observed.union(_section_stances(ex, columns))
            options = sorted((cell for cell in cells if math.dist(cell, anchor) <= _LANDMARK_RADIUS),
                             key=lambda p: (math.dist(p, anchor), math.dist(_center(p), origin), p))
            target, relaxed = _pick_stance(ex, state, (p for p in options if local(p)), relaxed=True)
            self._relaxed_target |= relaxed
            return target

        # A dense typed scan returns nearest matches first and can saturate well before the annulus.
        # Only then sparsely probe bearings in the loaded window; never turn a blind bearing into a move.
        def pick(stances):
            options = sorted((p for p in stances if in_annulus(p)),
                             key=lambda p: (_horizontal(origin, _center(p)), abs(p[1] - base[1]), p))
            target, relaxed = _pick_stance(ex, state, (p for p in options if local(p)), relaxed=True)
            self._relaxed_target |= relaxed
            return target

        if (dest := pick(observed)) is not None:
            return dest
        radius = min(self.minimum + 4, distance_limit)
        columns = set()
        for ux, uz in _DIRECTIONS:
            for distance in dict.fromkeys((radius, min(radius + 24, distance_limit), distance_limit)):
                cell = block_cell((origin[0] + ux * distance, base[1], origin[2] + uz * distance))
                if in_annulus(cell) and local(cell):
                    columns.add(cell)
        return pick(_section_stances(ex, sorted(columns, key=lambda p: (_horizontal(origin, _center(p)), p))))

    def run(self, ex, state):
        self.arrived = False
        self.traveled = 0.0
        self.target = self.landmark_target = None
        self._relaxed_target = False
        st = _fresh(ex, state)
        if not _dry_landed(st) or st.get("is_day") is False or is_night_shelter_window(st):
            raise Replan("突围远行只在白天干地出发")
        scope, origin = state.world_scope(), tuple(st["pos"])

        def check_hop(hop):
            _check_status(state, hop, scope)
            if hop.get("is_day") is False or is_night_shelter_window(hop):
                raise Replan("突围远行遇夜，交还夜间调度")
            return False  # A successful intermediate hop does not complete the route.
        deadline = monotonic() + self.route_budget_s
        memo = memo_for(state)
        current = origin
        if self.landmark:
            for _, kind, anchor in _landmarks(memo, origin):
                if self._waypoint_filter(ex, state, origin)(anchor):
                    self.landmark_target = kind, anchor
                    break
            if self.landmark_target is None:
                raise EnvBlocked("未找到可达方向的未开发地标", missing_predicate="breakout:landmark",
                                 searched_volume="地标台账", wake_on="chunk_moved")
            anchor = self.landmark_target[1]
        else:
            anchor = None
        try:
            if anchor is not None and _horizontal(current, anchor) > 48:
                def near_landmark(hop):
                    check_hop(hop)
                    return _horizontal(hop["pos"], anchor) <= 48

                # Intermediate hops require observed footing. Do not let the segmenter walk
                # onto the raw fingerprint: stop in its observation window and find a dry stance.
                ax, _, az = _center(anchor)
                st = yield from nav.move_segmented(
                    ex, state, (ax, current[1], az), rng=0, max_hops=32, deadline=deadline,
                    shore_on_wet=False, track_move_cells=True, reached=near_landmark,
                    waypoint_allowed=self._waypoint_filter(ex, state, current), relaxed_waypoints=True,
                )
                current = tuple(st["pos"])
            target = self.target = self._plan(ex, state, current, anchor=anchor)
            if target is None:
                raise EnvBlocked("未观察到可用的突围干燥落点", missing_predicate="breakout:dry_destination",
                                 searched_volume=f"当前观测范围内 {min(self.maximum, 128)} 格", wake_on="chunk_moved")
            st = _fresh(ex, state, scope)
            if not _dry_landed(st) or block_cell(st["pos"]) != block_cell(current):
                raise Replan("突围目的地核验期间出发站位已变")
            check_hop(st)
            yield from nav.move_segmented(
                ex, state, _center(target), rng=0, max_hops=32, deadline=deadline, shore_on_wet=False,
                track_move_cells=True, reached=check_hop,
                waypoint_allowed=self._waypoint_filter(ex, state, current), relaxed_waypoints=True,
            )
            st = _fresh(ex, state, scope)
        finally:
            if state.world_scope() == scope and (pos := state.st.get("pos")):
                self.traveled = _horizontal(origin, pos)
        landed = _dry_landed(st) and block_cell(st["pos"]) == target
        if landed and not _dry_at(ex, state, target):
            if not (self._relaxed_target and _plain_at(ex, state, target)):
                landed = False
            else:
                card_hit("C-1554", "突围目的地按普通实心地面确认抵达，不再要求干燥白名单")
        if not (landed and (self.landmark or self.traveled >= self.minimum)):
            raise Replan("突围移动未确认抵达干燥目标")
        memo.mark_grid_visited(st["pos"])
        if self.landmark_target is not None:
            kind, anchor = self.landmark_target
            memo.record_landmark(f"breakout_developed_{kind}", anchor)
        self.arrived = True
        card_hit("C-1342", "确认抵达未开发地标干地" if self.landmark else "确认抵达未访问网格干地")


class _BreakoutPit(NightShelter):
    """Use the existing two-block seal/dawn exit but never relocate to build it."""

    def _bury_stand(self, ex, state, cell, dim, scope, *, allow_lower=False):
        # Breakout crafting reserves exactly two exit blocks, so require the planned depth.
        st = self._cap_status(ex, state, cell, dim)
        _check_status(state, st, scope)
        if (shelter_hazard(state, st) or not hostile_clear(st, 8.0)
                or state.get_recent_hurt(max_age_s=3.0) or _horizontal(_center(cell), feet_pos(st)) > 0.15):
            raise Replan("突围封坑站位已不安全或不再居中")
        return st, cell

    def _box_move(self, ex, state, cell, dim):
        raise Replan("突围封坑不寻路调整站位")

    def _adjust_cap_stance(self, ex, st, stand_cell, *, retry=False):
        raise Replan("突围封坑只从已确认站位封顶")


def _seal_pit(ex, state, st, scope, *, night_work):
    cell = block_cell(st["pos"])
    if (not _dry_landed(st) or shelter_at_stance(state, st) is not None or not hostile_clear(st, 8.0)
            or _horizontal(_center(cell), feet_pos(st)) > 0.15):
        return False
    state.refresh_inventory(ex.client)
    blocks = _observed_blocks(ex, state, _bury_cells(cell), reason="突围核验两深封闭竖坑",
                              force=True, require_snapshot=True)
    plan = _plan_emergency_barehand_bury(blocks, *cell, stock=_bury_stock(state))
    if plan is None:
        return False
    edits = (*plan["dig_cells"], cell)
    if plan["anchor_cell"] is not None:
        edits = (*edits, plan["anchor_cell"])
    memo = memo_for(state)
    spawn = memo.get_spawn(dimension="overworld")
    if any(is_protected_cell(p) or memo.is_blocked(p) or _in_spawn_column(p, spawn) for p in edits):
        return False
    pit = _BreakoutPit(max_wait_s=0)
    yield from pit._seal_bury(ex, state, cell, "overworld", scope)
    st = _fresh(ex, state, scope)
    info = shelter_at_stance(state, st)
    if not (info and info["kind"] == BURY_MODE and info["cap"] == cell
            and block_cell(st["pos"]) == plan["dig_cells"][-1]):
        return False
    blocks = _observed_blocks(ex, state, (cell,), reason="突围复核竖坑封顶实块", force=True)
    if not _box_wall_matches(info["exit_plan"]["cap_item"], blocks.get(cell, {}).get("name")):
        return False
    if night_work:
        state.set_sealed_shelter({**info, "breakout_night_work": True})
    return True


class BreakoutPitCraft(Skill):
    """Useful 2×2 work without taking a wall, floor or exit block from a one-column pit."""

    name = "breakout_pit_craft"
    goal = "recovery:breakout_pit_craft"

    @staticmethod
    def next_item(state):
        if state.inventory_dirty:
            return None
        if state.count("torch") < 8 and state.count("stick") and any(
            state.count(coal) for coal in _ingredient_items("#coals")
        ):
            return "torch"
        planks = _ingredient_items("#planks")
        n_planks = sum(state.count(item) for item in planks)
        if state.count("stick") < 4 and n_planks >= 4 and sum(_bury_stock(state).values()) >= 4:
            return "stick"  # Never debit the last two blocks usable for the dawn exit.
        if n_planks < 4:
            return next((item for item in planks
                         if any(state.count(raw) for raw in _ingredient_items(RECIPES[item].ingredients[0][0]))), None)
        return None

    def run(self, ex, state):
        scope = state.world_scope()
        st = _fresh(ex, state)
        info = shelter_at_stance(state, st)
        if not (info and info.get("breakout_night_work") and info["kind"] == BURY_MODE
                and _dry_landed(st) and not should_open_shelter(state, st)):
            raise Replan("只能在已封闭的破局竖坑内原地合成")
        cap = tuple(info["cap"])
        x, y, z = cap
        shell = (cap, (x, y - 3, z), *((x + dx, y + dy, z + dz)
                                      for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for dy in (-2, -1)))
        blocks = _observed_blocks(ex, state, shell, reason="复核破局坑四壁封顶，才做随身合成", force=True)
        if not all(_bury_full(blocks.get(cell)) for cell in shell):
            raise Replan("封口或坑壁已变化，暂停室内作业")
        inv = state.refresh_inventory(ex.client)
        item = self.next_item(state)
        if item is None or _craft_needs_empty_slot(item, inv):
            raise EnvBlocked("封口内缺安全的随身合成条件", missing_predicate="breakout:pit_craft",
                             searched_volume="随身背包", wake_on="inventory_changed")
        fresh = _fresh(ex, state, scope)
        if block_cell(fresh["pos"]) != tuple(info["pos"]) or should_open_shelter(state, fresh):
            raise Replan("封口站位或昼夜变化，交还避险")
        before = state.count(item)
        result = craft_once(ex, state, item, before, craft_bag_counts(state, inv))
        yield rec("craft", result, item=item)
        if result.get("interrupted_by"):
            raise Replan("封口内随身合成被打断")
        state.refresh_inventory(ex.client)
        if state.world_scope() != scope or state.count(item) <= before:
            raise Replan("封口内随身合成未确认产出")
        card_hit("C-1342", f"L3 封口内完成随身合成 {item}")


def _shore_cells(origin):
    """Dry-bank candidates from the adjacent ring outwards, closest first."""
    x, y, z = origin
    return sorted(((x + dx, y + dy, z + dz)
                   for dx in range(-_WATER_SHORE_RADIUS, _WATER_SHORE_RADIUS + 1)
                   for dz in range(-_WATER_SHORE_RADIUS, _WATER_SHORE_RADIUS + 1)
                   if dx or dz for dy in (0, 1)),
                  key=lambda p: (max(abs(p[0] - x), abs(p[2] - z)), math.dist((x, y, z), p)))


def _water_surface_y(ex, state, st):
    """The water block that has air above it in the player's own column."""
    x, y, z = block_cell(st["pos"])
    blocks = _observed_blocks(ex, state, ((x, level, z) for level in (y - 1, y, y + 1, y + 2)),
                              reason="突围核对当前水面高度", max_age_s=1)
    for level in (y, y + 1, y - 1):
        surface = bare(blocks.get((x, level, z), {}).get("name"))
        above = bare(blocks.get((x, level + 1, z), {}).get("name"))
        if nav_control.is_water_block(surface) and above in _DRY_AIR:
            return level
    return None


def _water_exit(ex, state, st, scope, protected):
    from .escape import (
        _COVERED_CLEAR, _build_water_pillar, _find_soft_bank_dig_cell, _find_step_cell, _find_water_pillar,
        _water_place_reachable,
    )

    if not nav_control.available(ex):
        return False
    repaired = yield from try_low_roof_exit(ex, state, st, protected_fn=protected)
    if repaired is not None:
        return repaired
    cache = voxel_cache_for(state)
    if st.get("submerged"):
        lifted = yield from nav_control.control_surface_jump(ex, state)
        if lifted is not None:
            card_hit("C-1391", "突围沉水且头顶可通，先尝试上浮再找岸")
            st = _fresh(ex, state, scope)
            if _dry_landed(st):
                return True
    pos = tuple(st["pos"])
    x, y, z = block_cell(pos)
    shores = _shore_cells((x, y, z))
    blocks = _observed_blocks(ex, state, standing_cells(shores), reason="突围验证五格内的干燥水岸",
                              max_age_s=1)
    water_y = None
    surface_y_checked = False
    for shore in shores:
        if protected(shore) or not nav._dry_stance(blocks, shore, shore=True):
            continue
        if max(abs(shore[0] - x), abs(shore[2] - z)) <= 1:
            result = yield from nav_control.control_shore_climb(ex, state, shore, protected_fn=protected)
        else:
            # A bank two to five blocks away needs one verified surface crossing, not a jump.
            if not surface_y_checked:
                water_y, surface_y_checked = _water_surface_y(ex, state, st), True
            if water_y is None:
                break  # The surface is not observable; no farther bank can be verified either.
            card_hit("C-1391", "突围对五格内干岸尝试一次短渡")

            def permitted(snapshot, *, in_progress=False, retreat=False):
                return (state.world_scope() == scope and snapshot.get("alive") is not False
                        and snapshot.get("ready") is not False and not snapshot.get("in_lava")
                        and not snapshot.get("dimension_changing")
                        and (in_progress or snapshot.get("in_water") or snapshot.get("submerged")))

            result = yield from nav_control.control_coastal_swim(
                ex, state, _center(shore), water_y, permitted=permitted, segments=1)
        if result is not None:
            if result:
                return True
            break  # Never repeat an unmodified approach.
    st = _fresh(ex, state, scope)
    if not st.get("in_water") or st.get("submerged") is not False or math.dist(st["pos"], pos) > 0.75:
        return False
    state.refresh_inventory(ex.client)
    step = _find_step_cell(ex, state, st, cache, "overworld", set()) if total_placeable(state) else None
    cut = None if step is not None else _find_soft_bank_dig_cell(ex, st, cache, "overworld", set(), set())
    edit = step if step is not None else cut
    if (edit is not None and not protected(edit)
            and not cell_action_blocked(state, "place" if step is not None else "dig", edit)
            and (_water_place_reachable(ex, st, st["pos"], edit) if step is not None
                 else can_reach_block(ex, st, edit, passable=_COVERED_CLEAR, reject_waterlogged=True))):
        if step is not None:
            item = pick_placeable(state)
            result = ex.place(item, pos=list(step), stop_on=_STOP, retries=0)
            shore = (step[0], step[1] + 1, step[2])
            yield rec("place", result, pos=step, item=item, reason="breakout_shore_step")
        else:
            result = ex.dig(list(cut), collect=False, stop_on=_STOP, retries=0)
            shore = cut
            yield rec("dig", result, pos=cut, reason="breakout_shore_cut")
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("突围登岸改造被打断")
        cache.invalidate(edit, dimension="overworld")
        _fresh(ex, state, scope)
        return bool(not protected(shore) and _dry_at(ex, state, shore)
                    and (yield from nav_control.control_shore_climb(ex, state, shore, protected_fn=protected)))
    # No reachable bank or tread: a solid riverbed under an observed water column can be built up.
    if total_placeable(state) >= 2:
        plan = _find_water_pillar(ex, state, st, cache, "overworld", tuple(st["pos"]), set(),
                                  _WATER_PILLAR_BUDGET)
        if plan is not None and not protected(plan.base) and not protected(plan.landing):
            card_hit("C-1391", "突围无干岸可攀，沿水下实底搭一格水柱")
            return bool((yield from _build_water_pillar(
                ex, state, st, cache, "overworld", plan, set(), _WATER_PILLAR_BUDGET)))
    return False


def _pillar(ex, state, st, protected):
    from .mine_exit_steps import MIN_PILLAR_RISE, PILLAR_RESERVE, _build_pillar, pillar_landings
    from .surface_departure import _sky
    from .surface_return import _Guard

    if not nav_control.available(ex) or not hostile_clear(st, 8.0):
        return False
    origin = block_cell(st["pos"])
    if _horizontal(_center(origin), feet_pos(st)) > 0.15:
        return False
    state.refresh_inventory(ex.client)
    # An open-sky shallow pit needs one verified tread, not a full return-to-surface pillar.
    surface_pit = _sky(ex, origin) is True
    reserve = 0 if surface_pit else PILLAR_RESERVE
    min_rise = 1 if surface_pit else MIN_PILLAR_RISE
    limit = min(4, total_placeable(state) - reserve)
    if limit < min_rise:
        return False
    for dest in pillar_landings(ex, origin, limit, sky_open=True, state=state, min_rise=min_rise):
        rise = dest[1] - origin[1]
        if protected(dest) or any(protected((origin[0], y, origin[2])) for y in range(origin[1], dest[1] + 2)):
            continue
        if surface_pit:
            card_hit("C-1391", "地表露天浅坑降配一格垫柱，不留返程储备")
        guard = _Guard(ex, state)
        yield from guard.flow(_build_pillar(guard, origin, dest, cut_top=None, reserve=reserve))
        _, actual = guard.landing()
        if actual != (origin[0], origin[1] + rise, origin[2]):
            return False
        return (yield from nav_control.control_step_to(ex, state, _center(dest), protected_fn=protected,
                                                       stop_on=lambda: _STOP))
    return False


def _surface_rim_step(ex, state, st, scope, protected):
    """Cut one lip block above the pit floor, then climb the resulting one-block tread."""
    from . import mine_exit_steps as steps
    from .escape import _is_fast_breachable

    if not nav_control.available(ex) or not hostile_clear(st, 8.0):
        return False
    pick = best_pickaxe(state)
    if not pick:
        return False
    origin = block_cell(st["pos"])
    x, y, z = origin
    state.refresh_inventory(ex.client)
    for dx, dz in steps.CARDINALS:
        dest = (x + dx, y + 1, z + dz)
        support = (x + dx, y, z + dz)
        head = (x + dx, y + 2, z + dz)
        if any(protected(p) for p in (dest, support)) or cell_action_blocked(state, "move_to", dest):
            continue
        cells = {*steps.faces(dest), *steps.faces(support)}
        blocks = steps.read(ex, cells, force=True)
        if not steps.floor(blocks[support]):
            continue
        # The climb lands with the player's head in this cell; a solid or wet roof is not a tread.
        if steps.name(blocks[head]) not in _DRY_AIR:
            continue
        if steps.name(blocks[dest]) not in _DRY_AIR:
            if (cell_action_blocked(state, "dig", dest) or not _is_fast_breachable(blocks[dest], bool(pick))
                    or not steps._safe_cut(ex, st, dest, blocks)):
                continue
            card_hit("C-1391", "地表浅坑持镐削低一格坑沿作台阶")
            if not (yield from steps.action(
                "dig", lambda: ex.dig(list(dest), collect=False, stop_on=_STOP, retries=0),
                dest, state=state, reason="breakout_surface_lip",
            )):
                return False
            voxel_cache_for(state).invalidate(dest, dimension=scope[0])
            state.refresh_inventory(ex.client)
        fresh = _fresh(ex, state, scope)
        if not (_dry_landed(fresh) and block_cell(fresh["pos"]) == origin and hostile_clear(fresh, 8.0)):
            return False
        if not _dry_at(ex, state, dest):
            return False
        if (yield from nav_control.control_step_to(ex, state, _center(dest), max_steps=1,
                                                    protected_fn=protected, stop_on=lambda: _STOP)):
            fresh = _fresh(ex, state, scope)
            return _dry_landed(fresh) and block_cell(fresh["pos"]) == dest
        return False
    return False


def _underground_step(ex, state, st, scope, protected):
    """Make at most one adjacent, level foothold; never dig into an unobserved face."""
    from . import mine_exit_steps as steps
    from .escape import _avoids_recent_seal, _is_fast_breachable

    if not nav_control.available(ex) or not hostile_clear(st, 8.0):
        return False
    origin = block_cell(st["pos"])
    x, y, z = origin
    state.refresh_inventory(ex.client)
    for dx, dz in steps.CARDINALS:
        dest = x + dx, y, z + dz
        floor, _, head = steps.stance_cells(dest)
        below = steps.above(floor, -1)
        if any(protected(p) for p in (floor, dest, head)) or not _avoids_recent_seal(state, floor, dest, head):
            continue
        if cell_action_blocked(state, "move_to", dest):
            continue
        cells = {*steps.faces(head), *steps.faces(dest), below}
        blocks = steps.read(ex, cells, force=True)
        if not all(steps._pillar_dry(blocks.get(p, {})) for p in cells):
            continue
        cuts = tuple(p for p in (head, dest) if steps.name(blocks[p]) not in _DRY_AIR)
        pad = not steps.floor(blocks[floor])
        if (not cuts and not pad
                or any(cell_action_blocked(state, "dig", p) or not _is_fast_breachable(
                    blocks[p], bool(best_pickaxe(state))) for p in cuts)):
            continue
        if pad and (steps.name(blocks[floor]) not in _DRY_AIR or protected(below)
                    or not steps.floor(blocks[below]) or not total_placeable(state)
                    or cell_action_blocked(state, "place", floor)):
            continue

        for cell in cuts:
            st = _fresh(ex, state, scope)
            if not (_dry_landed(st) and block_cell(st["pos"]) == origin and hostile_clear(st, 8.0)):
                return False
            blocks = steps.read(ex, cells, force=True)
            if steps.name(blocks[cell]) in _DRY_AIR:
                continue
            if (protected(cell) or not _is_fast_breachable(blocks[cell], bool(best_pickaxe(state)))
                    or not all(steps._pillar_dry(blocks.get(p, {})) for p in cells)
                    or not steps._safe_cut(ex, st, cell, blocks)
                    or not steps._stable_roof(blocks[steps.above(cell, 1)])):
                return False
            if not (yield from steps.action(
                "dig", lambda: ex.dig(list(cell), collect=False, stop_on=_STOP, retries=0),
                cell, state=state, reason="breakout_side_cut",
            )):
                return False
            voxel_cache_for(state).invalidate(cell, dimension=scope[0])
            state.refresh_inventory(ex.client)

        st = _fresh(ex, state, scope)
        if not (_dry_landed(st) and block_cell(st["pos"]) == origin and hostile_clear(st, 8.0)):
            return False
        if pad:
            blocks = steps.read(ex, (floor, below, dest, head), force=True)
            if (protected(floor) or protected(below) or not steps.floor(blocks[below])
                    or not all(steps.name(blocks[p]) in _DRY_AIR for p in (floor, dest, head))
                    or not total_placeable(state) or not can_reach_block(
                        ex, st, floor, reach=nav.PLACE_REACH, sneaking=True, reject_waterlogged=True)):
                return False
            item = pick_placeable(state)
            if not (yield from steps.action(
                "place", lambda: ex.place(item, pos=list(floor), stop_on=_STOP, retries=0),
                floor, state=state, reason="breakout_side_pad",
            )):
                return False
            voxel_cache_for(state).invalidate(floor, dimension=scope[0])
            st = _fresh(ex, state, scope)
            if not (_dry_landed(st) and block_cell(st["pos"]) == origin and hostile_clear(st, 8.0)):
                return False
        if _dry_at(ex, state, dest):
            yield from nav_control.control_step_to(
                ex, state, _center(dest), max_steps=1, protected_fn=protected, stop_on=lambda: _STOP,
            )
            st = _fresh(ex, state, scope)
            return _dry_landed(st) and block_cell(st["pos"]) == dest
        return False
    return False


def _terrain_protection(memo, spawn):
    def protected(cell):
        return ((spawn is not None and _in_spawn_column(tuple(cell), spawn))
                or is_protected_cell(cell) or memo.is_blocked(cell) or memo.is_near_void_edge(cell, margin=3))
    return protected


def spawn_column_exit_ready(ex, state, st, spawn):
    return nav_control.can_walk_unstick(ex, st, protected_fn=_terrain_protection(memo_for(state), spawn))


def _leave_spawn_column(ex, state, st, scope, spawn, protected):
    start = block_cell(st["pos"])
    if (not _in_spawn_column(start, spawn) or not is_night_shelter_window(st) or not _dry_landed(st)
            or shelter_at_stance(state, st) is not None
            or not safe_for_night_work(state, st, clear_dist=8, min_hp=0.0)):
        return None
    if not (yield from nav_control.control_unstick(ex, state, protected_fn=protected, walk_only=True)):
        return None
    st = _fresh(ex, state, scope)
    landed = block_cell(st["pos"])
    if (not _dry_landed(st) or landed[1] != start[1] or not 1 <= _horizontal(landed, start) <= 2
            or protected(landed) or not safe_for_night_work(state, st, clear_dist=8, min_hp=0.0)
            or not _dry_at(ex, state, landed)):
        return None
    card_hit("C-1406", "C-1400：短控确认已离开出生柱，改在干燥落点封坑")
    center = _center(landed)
    if _horizontal(center, st["pos"]) > 0.15:
        # The short pulse need not finish centered enough to drop straight into the shaft.
        result = ex.move_to(pos=list(center), rng=0.15, timeout=2.0, retries=0, stop_on=_STOP)
        yield rec("move_to", result, pos=list(center), reason="center_spawn_exit_pit")
        if result.get("interrupted_by"):
            return None
        st = _fresh(ex, state, scope)
        if block_cell(st["pos"]) != landed:
            return None
    return st


def _forced_step(ex, state, st, scope, protected):
    """C-1554: one last-resort hand cut/pad step. Only an observed liquid, fire or void vetoes."""
    from . import mine_exit_steps as steps
    from .mine_return import _STEP_DIG_ERRORS, _STEP_PLACE_ERRORS, _is_preemption

    if not nav_control.available(ex):
        return False
    origin = block_cell(st["pos"])
    x, y, z = origin
    state.refresh_inventory(ex.client)
    placeable = total_placeable(state) > 0

    def act(op, call, cell):
        try:
            result = call()
        except Replan as err:
            if _is_preemption(err):
                raise
            code, _ = failure(err)
            if code not in (_STEP_DIG_ERRORS if op == "dig" else _STEP_PLACE_ERRORS):
                raise
            yield rec(op, pos=list(cell), error_code=code, reason="breakout_forced_escape")
            return False
        yield rec(op, result, pos=list(cell), reason="breakout_forced_escape")
        return True

    def pad(cell):
        state.refresh_inventory(ex.client)
        item = pick_placeable(state)
        if not item:
            return False
        ok = yield from act("place", lambda: ex.place(item, pos=list(cell), stop_on=_STOP, retries=0), cell)
        if ok:
            voxel_cache_for(state).invalidate(cell, dimension=scope[0])
        return ok

    def landed(cell):
        if not (yield from nav_control.control_step_to(ex, state, _center(cell), max_steps=1,
                                                       protected_fn=protected, stop_on=lambda: _STOP)):
            return False
        fresh = _fresh(ex, state, scope)
        return block_cell(fresh["pos"]) == cell

    def hazards(cells, cuts):
        # A cut must not open onto an observed liquid/fire behind the face (C-1554 keeps those).
        probe = set(cells) | {p for cell in cells for p in steps.faces(cell)} - set(cells)
        blocks = _observed_blocks(ex, state, sorted(probe), reason="C-1554 脱困前只读一次目标格", force=True)
        if any(_escape_hazard(blocks.get(c)) for c in cells):
            return None
        if any(_escape_hazard(blocks.get(p)) for cell in cuts for p in steps.faces(cell) if p not in cuts):
            return None
        return blocks

    sides = [((x + dx, y, z + dz), (x + dx, y + 1, z + dz), (x + dx, y - 1, z + dz))
             for dx, dz in steps.CARDINALS]
    for dest, head, floor in sides:
        if any(protected(c) for c in (dest, head, floor)):
            continue
        read = (dest, head, floor)
        blocks = _observed_blocks(ex, state, read, reason="C-1554 脱困前只读一次目标格", force=True)
        cuts = tuple(c for c in (head, dest) if steps.name(blocks.get(c, {})) not in _DRY_AIR)
        if cuts:
            blocks = hazards(read, cuts)
            if blocks is None:
                continue
        else:
            if any(_escape_hazard(blocks.get(c)) for c in read):
                continue
        if steps.name(blocks.get(floor, {})) in _DRY_AIR and not placeable:
            continue
        if any(blocks.get(cell, {}).get("diggable") is False for cell in cuts):
            continue
        ok = True
        for cell in cuts:
            if not (yield from act("dig", lambda: ex.dig(list(cell), collect=False, stop_on=_STOP, retries=0), cell)):
                ok = False
                break
            voxel_cache_for(state).invalidate(cell, dimension=scope[0])
        if not ok:
            continue
        if steps.name(blocks.get(floor, {})) in _DRY_AIR and not (yield from pad(floor)):
            continue
        if (yield from landed(dest)):
            card_hit("C-1554", "地形预检只是未确认：直接侧挖/垫脚脱困")
            return True
        return False

    # Straight down, only when the column below is observed diggable and the base is solid or paddable.
    below, base = (x, y - 1, z), (x, y - 2, z)
    if any(protected(c) for c in (below, base)):
        return False
    blocks = _observed_blocks(ex, state, (below, base), reason="C-1554 下挖一格前只读一次", force=True)
    if (any(_escape_hazard(blocks.get(c)) for c in (below, base))
            or steps.name(blocks.get(below, {})) in _DRY_AIR
            or steps.name(blocks.get(base, {})) in _DRY_AIR and not placeable):
        return False
    blocks = hazards((below, base), (below,))
    if blocks is None or blocks.get(below, {}).get("diggable") is False:
        return False
    if not (yield from act("dig", lambda: ex.dig(list(below), collect=False, stop_on=_STOP, retries=0), below)):
        return False
    voxel_cache_for(state).invalidate(below, dimension=scope[0])
    if steps.name(blocks.get(base, {})) in _DRY_AIR and not (yield from pad(base)):
        return False
    if (yield from landed(below)):
        card_hit("C-1554", "地形预检只是未确认：向下挖一格脱困")
        return True
    return False


class BreakoutTerrain(Skill):
    """Leave a stalled stance without retrying pathfinding, or build a strictly local night seal."""

    name = "breakout_terrain"
    goal = "recovery:breakout_terrain"

    def __init__(self, *, shelter_only=False, leave_spawn_column=False):
        super().__init__()
        self.shelter_only = shelter_only
        self.leave_spawn_column = leave_spawn_column
        self.unstuck = False
        if shelter_only:
            self.goal = "recovery:breakout_night_shelter"

    def run(self, ex, state):
        from .surface_return import is_underground

        self.unstuck = False
        st = _fresh(ex, state)
        scope, origin = state.world_scope(), tuple(st["pos"])
        memo = memo_for(state)
        spawn = memo.get_spawn(dimension="overworld") if self.leave_spawn_column else None
        was_wet = bool(st.get("in_water") or st.get("submerged"))

        protected = _terrain_protection(memo, spawn)

        tactic = None
        if not self.shelter_only and not self.leave_spawn_column:
            # 站在孤柱顶时 move_to/垫柱都只会继续空转；先挖自己的柱子落地（C-1559）。
            pillar_escape = yield from pillar_descent.escape_pillar_top(ex, state, pos=st["pos"], st=st)
            if pillar_escape:
                card_hit("C-1559", "孤柱顶逐格下挖脱困")
                tactic = "孤柱顶逐格下挖脱困"
            elif pillar_escape is not None:
                raise EnvBlocked("孤柱顶未能确认安全下挖落点", missing_predicate="breakout:terrain",
                                 searched_volume="当前脚列、脚下落点与四邻地面",
                                 wake_on="cell_or_inventory_changed")
        if self.leave_spawn_column:
            st = yield from _leave_spawn_column(ex, state, st, scope, spawn, protected)
        elif tactic is None and not self.shelter_only:
            if was_wet:
                if (yield from _water_exit(ex, state, st, scope, protected)):
                    tactic = "修岸或短控登上干地"
            elif _dry_landed(st) and (yield from nav_control.control_unstick(ex, state, protected_fn=protected)):
                tactic = "短控离开受阻脚格"
            if tactic is None:
                st = _fresh(ex, state, scope)
                if _dry_landed(st) and block_cell(st["pos"]) == block_cell(origin):
                    if is_underground(state):
                        if (yield from _underground_step(ex, state, st, scope, protected)):
                            tactic = "地下侧挖或垫脚后短控移离"
                    elif (yield from _pillar(ex, state, st, protected)):
                        tactic = "垫柱登上已核验的干燥边沿"
                    else:
                        # A shallow surface pit may owe its trap to an unclimbable lip, not to depth.
                        st = _fresh(ex, state, scope)
                        if (_dry_landed(st) and block_cell(st["pos"]) == block_cell(origin)
                                and (yield from _surface_rim_step(ex, state, st, scope, protected))):
                            card_hit("C-1391", "地表浅坑垫柱不足，削沿或直接登上一格台阶")
                            tactic = "地表削沿一级台阶"
            if tactic is not None:
                st = _fresh(ex, state, scope)
                cell = block_cell(st["pos"])
                if not (_dry_landed(st) and (was_wet or math.dist(st["pos"], origin) >= 0.30)
                        and not protected(cell) and _dry_at(ex, state, cell)):
                    tactic = None
                elif tactic == "地下侧挖或垫脚后短控移离":
                    card_hit("C-1353", tactic)
        if (tactic is None and st is not None and is_night_shelter_window(st) and not protected(block_cell(st["pos"]))
                and (yield from _seal_pit(ex, state, st, scope, night_work=self.shelter_only))):
            tactic = "落位并封好两格竖坑"
        if tactic is None and not self.shelter_only:
            st = _fresh(ex, state, scope)
            if _dry_landed(st) and block_cell(st["pos"]) == block_cell(origin):
                if (yield from _forced_step(ex, state, st, scope, protected)):
                    st = _fresh(ex, state, scope)
                    tactic = "强制侧挖、垫脚或下挖一格脱困"
        if tactic is None:
            raise EnvBlocked("未证实可安全脱困的地形动作", missing_predicate="breakout:terrain",
                             searched_volume="当前脚列、邻格及局部岸线", wake_on="cell_or_inventory_changed")
        self.unstuck = True
        card_hit("C-1342", tactic)
