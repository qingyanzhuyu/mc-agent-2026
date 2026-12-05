"""Open and replay a supported walking route to a buried Overworld structure."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import closing

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .combat_eval import best_melee_weapon, stalled_flee_kind
from .diamond_site import _descent_obstruction, _patch_descent_faces
from .field import scan_blocks
from .items import AIR, NAV_FAIL_CODES, SOLID_SUPPORT, bare, total_placeable
from .mine_return import _ceiling_cells, _ceiling_has, record_mine_trail, recorded_mine_waypoints
from .mine_shaft import horizontal_step, plug_descent_fluids, safe_horizontal_cell, saved_shaft_route, shaft_waypoints
from .mining import (
    SURFACE_MINE_COVER, MineStepUnsafe, MiningToolUnavailable, _CLEAR_WITH_COVER, _footing,
    _mine_column_cells, _safe_footing, dry_footing, matches_fluid, mine_step, safe_mine_column,
)
from .mining_terrain import mining_blocks
from .nav import NavRouteBlocked
from .night_shelter import _night_work_blocker, mine_side_trip_seals
from .observations import observe_block
from .pick_budget import iron_pick_count
from .reach_check import _protected
from .sightline import (
    ENTITY_EYE_REACH, Cell, block_cell, can_reach_block, can_see_block, eye_pos,
    eye_to_point_dist, feet_pos, foot_center, ray_clear_to_point,
)
from .stronghold import BRICKS, PORTAL_SCAN_BLOCKS, STRONGHOLD_MASONRY
from .terrain_scan import OCCLUDED
from .voxel_cache import voxel_cache_for
from .world_memo import STRUCTURE_FINGERPRINTS, memo_for

CAVE_LANDMARK_FINGERPRINTS = {
    "lush_caves": ("moss_block", "clay", "azalea", "flowering_azalea", "cave_vines",
                   "cave_vines_plant", "spore_blossom", "glow_lichen"),
    "deep_dark": ("sculk", *STRUCTURE_FINGERPRINTS["deep_dark"], "sculk_sensor",
                  "sculk_vein", "deepslate_bricks"),
    "amethyst_geode": ("amethyst_cluster", *STRUCTURE_FINGERPRINTS["amethyst_geode"], "smooth_basalt"),
}
FINGERPRINTS = {
    "trial_chambers": (*STRUCTURE_FINGERPRINTS["trial_chambers"], "tuff_bricks"),
    "stronghold": (*PORTAL_SCAN_BLOCKS, *STRONGHOLD_MASONRY, "iron_bars"),
    "ancient_city": ("reinforced_deepslate",),
    **CAVE_LANDMARK_FINGERPRINTS,
}
_ROOM_SHELL = {
    "trial_chambers": frozenset({
        "tuff_bricks", "polished_tuff", "chiseled_tuff", "chiseled_tuff_bricks",
        *(wax + stage + block for wax in ("", "waxed_")
          for stage in ("", "exposed_", "weathered_", "oxidized_")
          for block in ("cut_copper", "copper_grate")),
    }),
    "stronghold": frozenset(BRICKS),
    "ancient_city": frozenset({"deepslate_bricks", "deepslate_tiles", "sculk"}),
    "lush_caves": frozenset({"moss_block", "clay", "stone", "deepslate", "tuff"}),
    "deep_dark": frozenset({"sculk", "deepslate", "tuff", "deepslate_bricks"}),
    "amethyst_geode": frozenset({"smooth_basalt", "calcite", "amethyst_block"}),
}
# Cave shells must not expand the accepted footing for trials and strongholds.
_SOLID = SOLID_SUPPORT.union(_ROOM_SHELL["trial_chambers"], _ROOM_SHELL["stronghold"])
_CAVE_SOLID = _SOLID.union(*(_ROOM_SHELL[kind] for kind in CAVE_LANDMARK_FINGERPRINTS))
_TURNS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_MAX_ROUTE_CELLS = 768  # Camp-to-trials tunnels may run up to 320 blocks before the shaft is added.
_SEGMENT_CELLS = 32
_CHECKPOINT_CELLS = 8
_UNDERGROUND_Y = 24
_MAX_ROOF_BYPASS = 8
_MIN_BURIED_DEPTH = 12
_FINGERPRINT_SCAN_HEIGHT = 14
_ACCESS_RETRY_S = (90.0, 300.0, 600.0)
GEODE_UNDERGROUND_Y = 55
GEODE_MAX_DESCENT = 24
GEODE_ACCESS_BACKOFF_S = 600.0
GEODE_APPROACH_BUDGET_S = 45.0
DEFAULT_BURIED_MIN_HP = 10.0
CAVE_ENTRY_MIN_HP = 14
PASSIVE_GEODE_MIN_HP = 10.0
_GEODE_CLUSTER = "amethyst_cluster"
_GEODE_NO_CUT = frozenset({"budding_amethyst", _GEODE_CLUSTER})
_BURIED_HOSTILE_RANGE = 6.0
_AQUATIC_SIGHT = AIR | {"water", "flowing_water"}


class BuriedRouteBlocked(EnvBlocked):
    """The approach or its terrain failed, not a temporary work prerequisite."""


class _WorksitePressure(Replan):
    """Pause a primitive at its action guard and recover from the original tread."""


def blocked_access(
    kind: str, reason: str, *, route_failed: bool = True,
    target: Cell | None = None, delay: float = _ACCESS_RETRY_S[0],
) -> EnvBlocked:
    error = BuriedRouteBlocked if route_failed else EnvBlocked
    return error(reason, missing_predicate=f"buried_access:{kind}",
                 searched_volume=kind if target is None else f"{kind} {target}",
                 wake_on="cooldown", retry_after_s=delay)


def is_buried_route_failure(err: Replan) -> bool:
    return (isinstance(err, (BuriedRouteBlocked, NavRouteBlocked))
            or (not isinstance(err, EnvBlocked) and failure(err)[0] in NAV_FAIL_CODES))


def buried_access_retry_remaining(state: State, dim: str, kind: str, target: Cell) -> float:
    history = getattr(state, "_buried_access_backoff", None)
    previous = history.get((dim, kind, target)) if history else None
    return max(0.0, previous[1] - time.monotonic()) if previous is not None else 0.0


def _buried_hostile(st: dict, *, clearance: float = _BURIED_HOSTILE_RANGE) -> dict:
    hostile = st.get("nearest_hostile") or {}
    if not hostile:
        return {}
    dist = hostile.get("dist")
    name = bare(hostile.get("name"))
    if name == "warden" or type(dist) not in (int, float) or not math.isfinite(dist):
        return hostile
    # Creepers still need a fuse buffer; they cannot be handled by stationary melee.
    if name == "creeper":
        clearance += 2
    return hostile if dist <= clearance else {}


def _dry_worksite(state: State, st: dict, min_hp: float) -> bool:
    return (not state.safety_intent and st.get("on_ground") is True
            and not _night_work_blocker(state, st, clear_dist=None, min_hp=min_hp))


def buried_work_ready(state: State, st: dict, *, min_hp: float) -> bool:
    return _dry_worksite(state, st, min_hp) and not _buried_hostile(st)


def is_buried(kind: str, st: dict, target: Cell) -> bool:
    depth = 1 if kind in CAVE_LANDMARK_FINGERPRINTS else _MIN_BURIED_DEPTH
    return kind in FINGERPRINTS and feet_pos(st)[1] - target[1] >= depth

def shallow_cave_anchor(kind: str, st: dict, target: Cell) -> bool:
    return kind in CAVE_LANDMARK_FINGERPRINTS and 1 <= feet_pos(st)[1] - target[1] < _MIN_BURIED_DEPTH


def _cave_hit_direct(st: dict, pos, *, entity: bool, ex=None, read_block=None) -> bool:
    depth = feet_pos(st)[1] - block_cell(pos)[1]
    if abs(depth) >= _MIN_BURIED_DEPTH:
        return False
    if depth <= 1:  # The current layer includes its floor and shallow pool.
        return True
    if entity:
        return ray_clear_to_point(ex, eye_pos(st), pos, passable=_AQUATIC_SIGHT, read_block=read_block)
    return can_see_block(ex, st, pos, passable=_AQUATIC_SIGHT, read_block=read_block)


def cached_cave_hit_direct(state: State, st: dict, pos, *, entity: bool = False) -> bool:
    dim = str(st.get("dimension") or state.world_scope()[0])
    cache = voxel_cache_for(state)
    return _cave_hit_direct(st, pos, entity=entity, read_block=lambda cell: cache.peek_block(cell, dimension=dim))


def filter_cave_targets(ex: Executor, st: dict, kind: str, hits: list[dict], *, entity: bool = False) -> list[dict]:
    direct = []
    for hit in filter_buried_hits(st, kind, hits):
        if _cave_hit_direct(st, hit["pos"], entity=entity, ex=ex):
            direct.append(hit)
        else:
            card_hit("C-972", f"{kind} 浅层目标被遮挡，不作直达目标")
    return direct


def cached_cave_blocks(state: State, st: dict, memo, names: tuple[str, ...], radius: float) -> bool:
    try:
        origin = feet_pos(st)
    except Replan:
        return False
    dim = state.world_scope()[0]
    hits = voxel_cache_for(state).observed_positions(
        names, dimension=str(st.get("dimension") or dim), origin=origin, radius=radius, after=-math.inf,
    )
    return any(not memo.is_blocked(cell, dimension=dim, category="landmark")
               and cached_cave_hit_direct(state, st, cell) for cell in hits)


def filter_buried_hits(st: dict, kind: str, hits: list[dict]) -> list[dict]:
    """Treat large vertical gaps as different travel layers, even for exposed hits."""
    if not hits or kind not in FINGERPRINTS:
        return hits
    y = feet_pos(st)[1]
    cave = kind in CAVE_LANDMARK_FINGERPRINTS
    nearby = []
    below = above = False
    for hit in hits:
        dy = block_cell(hit["pos"])[1] - y
        if dy <= -_MIN_BURIED_DEPTH:
            below = True
        elif cave and dy >= _MIN_BURIED_DEPTH:
            above = True
        else:
            nearby.append(hit)
    if below:
        card_hit("C-696" if cave else "C-415", f"{kind} 下方隔层扫描命中不作为直接行走目标")
    if above:
        card_hit("C-940", f"{kind} 过滤上方至少 12 格的隔层扫描命中")
    return nearby


def _connected(route: Sequence[Cell]) -> bool:
    return (1 < len(route) <= _MAX_ROUTE_CELLS and len(set(route)) == len(route)
            and all(a[1] - b[1] in (0, 1) and abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1
                    for a, b in zip(route, route[1:])))


def access_route(
    state: State, current: Cell, kind: str, target: Cell, *, partial: bool = False,
) -> tuple[Cell, tuple[Cell, ...], bool] | None:
    options = ((anchor, route, complete) for anchor, route, complete in memo_for(state).landmark_accesses(kind)
               if (complete or partial) and math.dist(anchor, target) <= 16 and _connected(route))
    return min(options, key=lambda row: (current not in row[1], not row[2], math.dist(current, row[1][0])),
               default=None)


def nearby_shaft_route(state: State, kind: str, target: Cell) -> tuple[Cell, ...]:
    def close_enough(low: Cell) -> bool:
        return (low[1] <= _UNDERGROUND_Y and -4 <= low[1] - target[1] <= 48
                and math.hypot(low[0] - target[0], low[2] - target[2]) <= 160)

    shaft = memo_for(state).get_mine_shaft()
    if shaft is not None and close_enough(low := block_cell(shaft["lowest_pos"])):
        route = tuple(saved_shaft_route(shaft) or shaft_waypoints(state, shaft, target_y=low[1]))
        if _connected(route) and route[-1] == low:
            if kind in CAVE_LANDMARK_FINGERPRINTS and low[1] >= 20 and 0 <= low[1] - target[1] <= 2:
                card_hit("C-696", f"{kind} 复用 Y={low[1]} 的同层矿井")
            return route
    routes = (tuple(map(block_cell, trail)) for trail in recorded_mine_waypoints(state)
              if trail and close_enough(block_cell(trail[-1])))
    return min((route for route in routes if _connected(route)),
               key=lambda route: math.dist(route[-1], target), default=())


def near_underground_start(current: Cell, target: Cell) -> bool:
    """Geometry only; the start still needs a verified roof."""
    return (current[1] <= _UNDERGROUND_Y
            and math.hypot(current[0] - target[0], current[2] - target[2]) <= 128)


def underground_start(ex: Executor, current: Cell, target: Cell) -> bool:
    """Low altitude alone is not proof of a cave on a void island."""
    return (near_underground_start(current, target)
            and _ceiling_has(ex, _ceiling_cells(*current),
                             lambda name: name in _SOLID or name in (OCCLUDED, "bedrock"),
                             opaque_roof=True) is True)


def _room_at(
    ex: Executor, st: dict, kind: str, cell: Cell, hits: list[dict], visited: set[Cell], *, solid: frozenset[str],
) -> bool:
    if not any(abs(hit["pos"][1] - cell[1]) <= 3 and can_see_block(ex, st, hit["pos"])
               for hit in hits):
        return False
    x, y, z = cell
    adjacent = [(x + dx, y, z + dz) for dx, dz in _TURNS]
    # A tunnel may see into the room before the player has entered. Require a structural
    # floor, ceiling or wall at the player's own stance, plus space to continue inside.
    around = [(x, y - 1, z), (x, y + 2, z), *adjacent, *((a, y + 1, c) for a, _, c in adjacent)]
    shell = _ROOM_SHELL[kind]
    return (any(bare(block.get("name")) in shell for block in mining_blocks(ex, around, need_props=False).values())
            and any(other not in visited and dry_footing(ex, other, solid) for other in adjacent))


def _reachable_geode_cluster(ex: Executor, state: State, st: dict, here: Cell, hits: list[dict]) -> bool:
    for hit in hits:
        p = block_cell(hit["pos"])
        if ((p[0], p[2]) == (here[0], here[2]) and p[1] <= here[1] + 1
                or _protected(state, p)
                or not can_reach_block(ex, st, p, reject_waterlogged=True)):
            continue
        block = observe_block(ex, p, force=True)
        if (bare(block.get("name")) == _GEODE_CLUSTER
                and block.get("diggable") is not False and not matches_fluid(block)):
            return True
    return False


def _safe_descent(
    ex: Executor, landing: Cell, seen: set[Cell], supports: set[Cell], *, solid: frozenset[str],
    surface: bool = False,
) -> bool:
    x, y, z = landing
    return (landing not in seen
            and not any((x, y + dy, z) in supports for dy in (0, 1, 2))
            and safe_mine_column(ex, landing, solid=solid, force=True, surface=surface))


def _bypass_roof(
    ex: Executor, cell: Cell, target: Cell, seen: set[Cell], supports: set[Cell], *, solid: frozenset[str],
    surface: bool = False,
) -> list[Cell]:
    """Find a level detour to a supported drop beyond the four rejected neighbors."""
    x, y, z = cell
    options: list[list[Cell]] = []
    for dx, dz in _TURNS:
        lateral: list[Cell] = []
        for distance in range(1, _MAX_ROOF_BYPASS + 1):
            xx, zz = x + dx * distance, z + dz * distance
            if math.hypot(xx - target[0], zz - target[2]) > _MAX_ROOF_BYPASS:
                break
            down, flat = (xx, y - 1, zz), (xx, y, zz)
            if lateral and _safe_descent(ex, down, seen, supports, solid=solid, surface=surface):
                options.append(lateral)
                break
            if (flat in seen or flat in supports or (xx, y + 1, zz) in supports
                    or not safe_horizontal_cell(ex, flat, solid=solid, require_observed=True)):
                break
            lateral.append(flat)
    return min(options, key=len, default=[])


def _repair_descent(travel: BuriedTravel, here: Cell, landing: Cell, route_space: set[Cell],
                    supports: set[Cell], *, surface: bool) -> Generator[dict, None, bool]:
    """Use the existing fluid or support repair, then re-probe the entire envelope."""
    ex, state = travel.ex, travel.state
    x, y, z = landing
    cuts = ((x, y, z), (x, y + 1, z), (x, y + 2, z))
    protected = route_space | supports
    if protected.intersection(cuts) or any(_protected(state, c) for c in cuts):
        return False
    envelope = _mine_column_cells(landing)
    blocks = mining_blocks(ex, [*envelope, (x, y - 2, z)], force=True)

    def safe_stance(st: dict) -> bool:
        travel.check_budget()
        return travel.check(st) == here and travel.has_dry_entry(here)

    protected.update(c for c in envelope if _protected(state, c))
    if any(matches_fluid(block) for block in blocks.values()):
        repaired = yield from plug_descent_fluids(
            ex, state, here, landing, protected=protected, max_blocks=2,
            guard=lambda st, _: safe_stance(st), allow_scoop=False,
        )
    else:
        issue = _descent_obstruction(blocks.__getitem__, landing, cuts, protected, repair=True, known_air=route_space)
        if issue is None or not 0 < len(issue.repairs) <= 3:
            return False
        repaired = yield from _patch_descent_faces(ex, state, here, landing, issue.repairs, guard=safe_stance)
    if repaired and safe_mine_column(ex, landing, solid=travel.solid, force=True, surface=surface):
        card_hit("C-1079", f"{travel.kind} 封堵流体或补洞后重新确认安全阶梯列 {landing}")
        return True
    return False


class BuriedTravel:
    def __init__(
        self, ex: Executor, state: State, kind: str, st: dict, *,
        target: Cell | None = None, check_now: bool = True, min_hp: float = DEFAULT_BURIED_MIN_HP,
        budget_s: float | None = None, segment_cells: int | None = None,
    ) -> None:
        self.ex, self.state, self.kind = ex, state, kind
        self.segment_cells = max(1, int(segment_cells or _SEGMENT_CELLS))
        self.solid = _CAVE_SOLID if kind in CAVE_LANDMARK_FINGERPRINTS else _SOLID
        if kind == "ancient_city":
            self.solid = SOLID_SUPPORT | _ROOM_SHELL[kind]
        self.protected_seals = frozenset(mine_side_trip_seals(state, st))
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.target = target
        self._retry_key = (self.scope[0], kind, target)
        self.hp = st.get("health", 20.0)
        self.min_hp = min_hp
        self._marked_low_hp = False
        self.deadline = None if budget_s is None else time.monotonic() + budget_s
        if target is not None and (remaining := buried_access_retry_remaining(state, self.scope[0], kind, target)) > 0:
            card_hit("C-638", f"{kind} 锚点 {target} 仍在入口退避期，跳过本次尝试")
            raise self._access_error("地下结构入口仍在冷却", remaining, route_failed=False)
        if check_now:
            self.check(st)

    def _access_error(self, reason: str, delay: float, *, route_failed: bool = True) -> EnvBlocked:
        return blocked_access(self.kind, reason, route_failed=route_failed, target=self.target, delay=delay)

    def blocked(self, reason: str, *, route_failed: bool = True, min_delay: float = 0.0) -> EnvBlocked:
        delay = max(min_delay, _ACCESS_RETRY_S[0])
        if self.target is not None:
            history = getattr(self.state, "_buried_access_backoff", None)
            if history is None:
                history = self.state._buried_access_backoff = {}
            previous = history.get(self._retry_key)
            level = 0 if previous is None else min(previous[0] + 1, len(_ACCESS_RETRY_S) - 1)
            if self.kind == "amethyst_geode" and level:
                delay = max(delay, GEODE_ACCESS_BACKOFF_S)
                card_hit("C-947", "同一晶洞入口再次受阻，退避 600 秒")
            else:
                delay = max(delay, _ACCESS_RETRY_S[level])
            history[self._retry_key] = (level, time.monotonic() + delay)
            if level:
                card_hit("C-638", f"{self.kind} 锚点 {self.target} 再次受阻，入口退避 {delay:g}s")
        return self._access_error(reason, delay, route_failed=route_failed)

    def clear_backoff(self) -> None:
        history = getattr(self.state, "_buried_access_backoff", None)
        if history is not None:
            history.pop(self._retry_key, None)

    def check_budget(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            if self.kind == "trial_chambers":
                # The route is checkpointed every 8 treads; the next trip resumes at the same camp.
                card_hit("C-1533", "试炼密室隧道用完按距离放宽的本趟预算，保存已掘进段并冷却")
                raise self.blocked("试炼密室隧道达本趟预算，保留已确认通路下趟续挖", route_failed=False)
            card_hit("C-947", "晶洞接近耗尽 45 秒预算，停止后续动作并冷却该锚点")
            raise self.blocked("晶洞接近耗尽本次预算", route_failed=False, min_delay=GEODE_ACCESS_BACKOFF_S)

    def _check_context(self, st: dict) -> None:
        if self.state.world_scope() != self.scope or self.ex._preempt_epoch != self.epoch:
            raise Replan("地下结构通路被抢占或世界已变化")
        if not _dry_worksite(self.state, st, 0) or st.get("health", 20.0) < self.hp:
            # An actual hit, unsafe footing or Safety interposition is not a local recovery.
            raise self.blocked("地下结构通路站位或受伤状态不安全", route_failed=False)

    def check(self, st: dict) -> Cell:
        self._check_context(st)
        hp = st.get("health", 20.0)
        if hp < self.min_hp or _buried_hostile(st):
            raise self.blocked("地下结构通路血量或敌情不安全", route_failed=False)
        return block_cell(feet_pos(st))

    def _defend(self, st: dict, hostile: dict) -> Generator[dict, None, None]:
        ex, state = self.ex, self.state
        target_id = hostile.get("id")
        if stalled_flee_kind(hostile, radius=_BURIED_HOSTILE_RANGE) != "melee" or st.get("health", 20.0) < self.min_hp:
            return
        observed = ex.client.get_entities(radius=6, types=["hostile"])
        entities = observed.get("entities") or ()
        if (observed.get("ready") is False or len(entities) != 1 or entities[0].get("id") != target_id
                or not entities[0].get("pos") or entities[0].get("health") == 0):
            return
        x, y, z = entities[0]["pos"]
        aim = (x, y + 1, z)
        weapon = best_melee_weapon(state, st)
        if not weapon or eye_to_point_dist(st, aim) > ENTITY_EYE_REACH or not ray_clear_to_point(ex, eye_pos(st), aim):
            return
        self.check_budget()
        card_hit("C-1079", f"{self.kind} 地下通路遭近战敌怪，原地自卫不追击")
        try:
            receipt = ex.attack(target_id, weapon=weapon, chase=False, max_hits=4, timeout_ms=2600,
                                stop_on=("hurt", "death"))
        except Replan as err:
            code, extra = failure(err)
            if (ex._preempt_epoch != self.epoch or extra.get("interrupted_by") or extra.get("dimension_changed")
                    or code not in ("out_of_reach", "blocked_by_wall")):
                raise
            yield rec("attack", entity_id=target_id, error_code=code, reason="buried_structure_defense")
            return
        yield rec("attack", receipt, entity_id=target_id, landmark=self.kind, reason="buried_structure_defense")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("地下结构自卫被打断")

    def _step(self, landing: Cell, *, reason: str) -> Generator[dict, None, dict]:
        self.check_budget()
        dest = list(foot_center(landing))
        receipt = self.ex.move_to(pos=dest, rng=0, timeout=6, retries=0, stop_on=("hurt", "death"))
        yield rec("move_to", receipt, pos=dest, landmark=self.kind, reason=reason)
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("地下结构通路被打断或切换维度")
        after = self.state.refresh_status(self.ex.client, max_age_s=0)
        self._check_context(after)
        if block_cell(feet_pos(after)) != landing:
            raise self.blocked(f"未到达已确认的地下通路落脚格: {landing}")
        return after

    def ready(self, st: dict, route: Sequence[Cell] = (), *, index: int = -1) -> Generator[dict, None, Cell]:
        """Recover only from a stationary, dry tread; never chase or dig under pressure."""
        self._check_context(st)
        here = block_cell(feet_pos(st))
        if hostile := _buried_hostile(st):
            self.require_dry_entry(here)
            yield from self._defend(st, hostile)
            st = self.state.refresh_status(self.ex.client, max_age_s=0)
            self._check_context(st)
            if block_cell(feet_pos(st)) != here:
                raise Replan("地下结构自卫后站位变化")
            if _buried_hostile(st) and route:
                i = index % len(route)
                if route[i] == here and i > 0:
                    rear = route[i - 1]
                    x, y, z = here
                    if (dry_footing(self.ex, rear, self.solid)
                            and (rear[1] == y or bare(observe_block(self.ex, (x, y + 2, z), force=True).get("name"))
                                 in AIR - {"void_air"})
                            and safe_horizontal_cell(self.ex, rear, solid=self.solid, force=True,
                                                     require_observed=True)):
                        card_hit("C-1079", f"{self.kind} 遇近敌后沿已确认的阶梯后退")
                        st = yield from self._step(rear, reason="buried_structure_retreat")
                        # Triangle bound: do not re-enter a tread still within enemy range.
                        if (not _buried_hostile(st, clearance=_BURIED_HOSTILE_RANGE + math.dist(here, rear))
                                and dry_footing(self.ex, here, self.solid)):
                            st = yield from self._step(here, reason="buried_structure_resume")
                        else:
                            raise self.blocked("已沿地下通路退避近敌，原站位仍不安全", route_failed=False)
        if not _buried_hostile(st) and st.get("health", 20.0) < self.min_hp:
            from ..loop.starter_skills import best_food

            self.require_dry_entry(here)
            self.state.refresh_inventory(self.ex.client)
            if st.get("food", 20) < 18 and (food := best_food(self.state)):
                self.check_budget()
                card_hit("C-1079", f"{self.kind} 地下通路低血，在干燥无敌站位补食")
                receipt = self.ex.use_item(food, stop_on=("hurt", "death"))
                yield rec("use_item", receipt, item=food, landmark=self.kind, reason="buried_structure_recovery")
                if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                    raise Replan("地下结构补食被打断")
                self.state.invalidate_inventory()
                st = self.state.refresh_status(self.ex.client, max_age_s=0)
            # Natural regeneration is asynchronous. Bound the wait and recheck every poll.
            until = time.monotonic() + 5
            while st.get("health", 20.0) < self.min_hp and st.get("food", 20) >= 18:
                self._check_context(st)
                self.check_budget()
                if _buried_hostile(st) or time.monotonic() >= until or block_cell(feet_pos(st)) != here:
                    break
                time.sleep(0.25)
                st = self.state.refresh_status(self.ex.client, max_age_s=0)
        cell = self.check(st)
        if cell != here:
            raise Replan("地下结构应对期间站位变化")
        if st.get("health", 20.0) < 14 and self.min_hp < 14 and not self._marked_low_hp:
            self._marked_low_hp = True
            card_hit("C-1079", f"{self.kind} 按十血门槛继续地下作业")
            if self.kind == "amethyst_geode":
                card_hit("C-947", "安全晶洞站位以 10 点血量门槛继续作业")
        return cell

    def has_dry_entry(self, cell: Cell) -> bool:
        footing = _footing(self.ex, cell, force=True)
        if not _safe_footing(footing, self.solid, allow_cover=True):
            return False
        if not _safe_footing(footing, self.solid):
            card_hit("C-668", f"{self.kind} 入口放行脚下有实底的干燥地被")
        return True

    def require_dry_entry(self, cell: Cell) -> None:
        if not self.has_dry_entry(cell):
            raise self.blocked(f"结构入口净空或承重不安全: {cell}")

    def follow(self, st: dict, route: Sequence[Cell]) -> Generator[dict, None, bool]:
        ex, state = self.ex, self.state
        here = yield from self.ready(st)
        if here not in route:
            raise self.blocked("未到已记录的地下结构入口")
        self.require_dry_entry(here)
        index = route.index(here)
        for i in range(index + 1, len(route)):
            landing = route[i]
            if (not dry_footing(ex, landing, self.solid)
                    or not safe_horizontal_cell(ex, landing, solid=self.solid, force=True, require_observed=True)):
                raise self.blocked(f"已记录通路净空、承重或流体变化: {landing}")
            if (yield from self.ready(state.st, route, index=i - 1)) != route[i - 1]:
                raise self.blocked("地下通路落脚偏离已登记阶梯")
            self.check_budget()
            if i == index + 1:
                card_hit("C-415", f"{self.kind} 沿已记录的干燥入口逐格下行")
            yield from self._step(landing, reason="buried_structure_access")
        if index + 1 < len(route):
            yield from self.ready(state.st, route)
        return index + 1 < len(route)

    def excavate(
        self, route: list[Cell], target: Cell | None = None, *, underground: bool = False,
    ) -> Generator[dict, None, None]:
        ex, state, kind = self.ex, self.state, self.kind
        geode = kind == "amethyst_geode"
        if target is None:
            target = self.target
            if target is None:
                raise TypeError("BuriedTravel.excavate requires a target")
        if geode and route[-1][1] - target[1] > GEODE_MAX_DESCENT and not iron_pick_count(state):
            card_hit("C-947", "实际晶洞开凿起点高差超过 24 格，无铁级镐不下挖")
            raise self.blocked("下挖超过 24 格的晶洞通路需要铁级镐", route_failed=False)
        memo = memo_for(state)
        visited = set(route)
        supports = {(x, y - 1, z) for x, y, z in route}
        heading = 0
        if len(route) > 1:
            a, b = route[-2:]
            heading = (_TURNS.index((b[0] - a[0], b[2] - a[2])) + 1) % len(_TURNS)
        complete = False
        resumable = True
        start_len = saved_len = len(route)
        marked_descent = False
        detour: list[Cell] = []
        skipped_scan = False

        def save_route(*, complete: bool = False) -> None:
            nonlocal saved_len
            memo.record_landmark(kind, target, meta={"access_route": tuple(route), "access_complete": complete})
            saved_len = len(route)

        def before_action(st: dict, cut: Cell | None) -> None:
            self._check_context(st)
            if block_cell(feet_pos(st)) != route[-1]:
                raise self.blocked("开凿站位已偏离")
            if st.get("health", 20.0) < self.min_hp or _buried_hostile(st):
                raise _WorksitePressure("地下开凿动作前出现近敌或血量不足")
            if cut is not None and (cut in supports or cut in self.protected_seals or _protected(state, cut)
                                    or not can_reach_block(ex, st, cut, reject_waterlogged=True,
                                                           passable=_CLEAR_WITH_COVER if surface else AIR)):
                raise MineStepUnsafe("cut", "开凿会破坏既有台阶承重，或切点受保护、不可达")
            if geode and cut is not None:
                name = bare(observe_block(ex, cut, force=True).get("name"))
                if name in _GEODE_NO_CUT:
                    card_hit("C-670", "晶洞开路绕开紫水晶母岩或待采成熟簇")
                    raise MineStepUnsafe("cut", "晶洞开凿不能破坏紫水晶母岩或成熟簇")
                if name not in self.solid and not (surface and name in SURFACE_MINE_COVER):
                    raise MineStepUnsafe("cut", "晶洞开凿切点不再是已确认的安全岩体")
            self.check_budget()

        def trace_steps(make_steps: Callable[[], Generator[dict, None, object]], *,
                        surface_cut: bool = False) -> Generator[dict, None, None]:
            for retried in (False, True):
                try:
                    with closing(make_steps()) as steps:
                        for step in steps:
                            if surface_cut and bare((step.get("result") or {}).get("dug")) in SURFACE_MINE_COVER:
                                card_hit("C-803", f"{kind} 起挖清除地表雪层或地被")
                            if step.get("reason") == "plug_cave_breach" and not step.get("error_code"):
                                card_hit("C-803", f"{kind} 封堵开凿时暴露的自然洞口")
                            yield step
                    return
                except _WorksitePressure as err:
                    if retried:
                        raise self.blocked(str(err), route_failed=False) from err
                    fresh = state.refresh_status(ex.client, force_network=True)
                    if (yield from self.ready(fresh, route)) != route[-1]:
                        raise self.blocked("近敌应对后开凿站位已偏离", route_failed=False)

        def cut_stair(candidate: Cell) -> Generator[dict, None, MineStepUnsafe | None]:
            try:
                yield from trace_steps(lambda: mine_step(
                    ex, state, candidate, solid=self.solid, collect_ores=(),
                    plug_caves=seal_incidental_caves and total_placeable(state) >= 4,
                    before_action=before_action, surface=surface,
                ), surface_cut=surface)
            except MineStepUnsafe as err:
                fresh = state.refresh_status(ex.client, max_age_s=0, force_network=True)
                if ((yield from self.ready(fresh, route)) != route[-1]
                        or not dry_footing(ex, route[-1], self.solid, surface=surface)):
                    raise
                return err
            return None

        try:
            while True:
                here = route[-1]
                if geode:
                    # Shell fingerprints can crowd reachable clusters out of a mixed scan.
                    clusters = scan_blocks(ex, state, types=_GEODE_CLUSTER, radius=7, verify=False)["blocks"]
                    st = state.st
                    if (yield from self.ready(st, route)) != here:
                        raise self.blocked("未在已确认的阶梯末端落地")
                    if _reachable_geode_cluster(ex, state, st, here, clusters):
                        self.require_dry_entry(here)
                        complete = True
                        card_hit("C-670", "阶梯上已能安全触达成熟簇，停止开路")
                        return
                hits = []
                scan_in_range = here[1] <= target[1] + _FINGERPRINT_SCAN_HEIGHT
                if scan_in_range and (not geode or here[1] <= target[1] + 2):
                    hits = scan_blocks(ex, state, types=FINGERPRINTS[kind], radius=10, verify=False)["blocks"]
                elif not scan_in_range and not skipped_scan:
                    card_hit("C-803", f"{kind} 高处下掘跳过远离目标层的指纹扫描")
                    skipped_scan = True
                st = state.st
                x, y, z = yield from self.ready(st, route)
                if (x, y, z) != route[-1]:
                    raise self.blocked("未在已确认的阶梯末端落地")
                if y <= target[1] + 2 and hits and _room_at(ex, st, kind, route[-1], hits, visited, solid=self.solid):
                    complete = True
                    card_hit("C-415", f"{kind} 已踏入有支撑净空的结构入口，停止开挖")
                    return
                if len(route) >= _MAX_ROUTE_CELLS:
                    raise self.blocked("已达地下结构通路的最大阶梯长度")
                if underground and len(route) - start_len >= self.segment_cells:
                    card_hit("C-705", f"{kind} 已到本趟掘进上限，保留入口至新落脚点供下一趟续挖")
                    raise self._access_error("本段地下掘进已到步数上限，可沿已确认的通路续挖",
                                             2.0, route_failed=False)
                landing = None
                surface = len(route) <= 3 and not underground
                # Once a fingerprint is in scan range, a breach may be the room entrance.
                seal_incidental_caves = kind in CAVE_LANDMARK_FINGERPRINTS and not hits
                if not detour and y > target[1]:
                    turns = _TURNS[heading:] + _TURNS[:heading]
                    if underground:
                        turns = sorted(turns, key=lambda d: abs(x + d[0] - target[0]) + abs(z + d[1] - target[2]))
                    else:
                        turns = sorted(turns,
                                       key=lambda d: (x + d[0] - target[0]) ** 2 + (z + d[1] - target[2]) ** 2)
                    last_unsafe = None
                    repair_candidates = []
                    for dx, dz in turns:
                        candidate = (x + dx, y - 1, z + dz)
                        if not _safe_descent(ex, candidate, visited, supports, solid=self.solid, surface=surface):
                            repair_candidates.append(candidate)
                            continue
                        if (err := (yield from cut_stair(candidate))) is not None:
                            last_unsafe = err
                            continue
                        landing = candidate
                        if (underground and not marked_descent
                                and abs(candidate[0] - target[0]) + abs(candidate[2] - target[2])
                                < abs(x - target[0]) + abs(z - target[2])):
                            card_hit("C-705", f"{kind} 从地下沿接近指纹的安全方向下阶")
                            marked_descent = True
                        if last_unsafe is not None:
                            card_hit("C-637", f"{kind} 开阶失败后仍在安全原脚格，换向下阶成功")
                        elif (dx, dz) != _TURNS[heading]:
                            card_hit("C-637", f"{kind} 按目标距离和安全列筛选改走另一方向")
                        heading = (_TURNS.index((dx, dz)) + 1) % len(_TURNS)
                        break
                    else:
                        detour = _bypass_roof(ex, route[-1], target, visited, supports,
                                              solid=self.solid, surface=surface)
                        if detour:
                            card_hit("C-637", f"{kind} 四向均无法下阶，沿侧壁绕行")
                        elif repair_candidates and total_placeable(state):
                            air = visited | {(a, b + 1, c) for a, b, c in route}
                            for candidate in repair_candidates:
                                if not (yield from _repair_descent(self, here, candidate, air, supports,
                                                                  surface=surface)):
                                    continue
                                if (err := (yield from cut_stair(candidate))) is not None:
                                    last_unsafe = err
                                    continue
                                landing = candidate
                                heading = (_TURNS.index((landing[0] - x, landing[2] - z)) + 1) % len(_TURNS)
                                break
                        if landing is None and not detour:
                            reason = f"阶梯列有流体、未知格或缺少承重，四向、侧壁绕行和安全封补均不可用: {route[-1]}"
                            if last_unsafe is not None:
                                reason += f"；{last_unsafe}"
                            raise self.blocked(reason) from last_unsafe
                if landing is None:
                    if detour:
                        landing = detour.pop(0)
                    else:
                        dx, dz = min(_TURNS, key=lambda d: abs(x + d[0] - target[0]) + abs(z + d[1] - target[2]))
                        landing = (x + dx, y, z + dz)
                        if (abs(landing[0] - target[0]) + abs(landing[2] - target[2])
                                >= abs(x - target[0]) + abs(z - target[2])):
                            raise self.blocked("抵达指纹层但未找到可步入的结构空腔")
                    if landing in visited:
                        raise self.blocked("下掘绕回已走过的台阶")
                    yield from trace_steps(lambda: horizontal_step(
                        ex, state, landing, solid=self.solid, avoid_caves=False,
                        plug_caves=seal_incidental_caves and total_placeable(state) >= 4,
                        before_action=before_action,
                    ))
                self._check_context(state.st)
                if block_cell(feet_pos(state.st)) != landing:
                    raise self.blocked(f"开凿后未确认站稳在 {landing}")
                route.append(landing)
                visited.add(landing)
                supports.add((landing[0], landing[1] - 1, landing[2]))
                if underground and len(route) - saved_len >= _CHECKPOINT_CELLS:
                    save_route()
        except MiningToolUnavailable as err:
            raise self.blocked(str(err), route_failed=False) from err
        except MineStepUnsafe as err:
            resumable = False
            raise self.blocked(str(err)) from err
        except Replan as err:
            resumable = not is_buried_route_failure(err)
            raise
        finally:
            if state.world_scope() == self.scope and _connected(route):
                # An underground branch can extend a known exit but cannot assert a new surface entry.
                surface_entry = not underground and (not geode or route[0][1] >= GEODE_UNDERGROUND_Y)
                record_mine_trail(state, route, scope=self.scope, dry_descent=True, surface_entry=surface_entry,
                                  extend=underground or not surface_entry, allow_level=underground or not surface_entry)
                if resumable and (complete or len(route) != saved_len):
                    save_route(complete=complete)
                elif not resumable:
                    if saved_len > start_len:
                        memo.record_landmark(kind, target, meta={"access_route": None, "access_complete": False})
                    card_hit("C-674", f"{kind} 开凿死路的已走台阶只保留作返程")
