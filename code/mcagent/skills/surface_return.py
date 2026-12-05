"""Return by the recorded mine route or climb verified short treads to open sky."""
from __future__ import annotations

import math
import time
from contextlib import closing
from dataclasses import dataclass, field
from itertools import chain, pairwise
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import (
    EnvBlocked, Replan, _move_coordinate, _same_hostile, effective_hostile_flee_dist,
    lower_melee_out_of_reach, safety_proximity_hostile,
)
from . import mine_exit_steps as steps, mine_exit_supply as supply, mine_return, nav_control
from .action_cell_backoff import attempt_cell_action, cell_action_blocked, next_cell_retry
from .base import Skill, failure, rec
from .brake_remedies import secure_footing
from .combat_eval import _RELOG_THROUGH_COVER_MOBS
from .escape import _ranged_threat_pos
from .items import AIR, SOLID_SUPPORT, SkillTerrain, bare, total_placeable
from .mine_shaft import DEEP_SHAFT_MAX_Y, remember_returned_shaft, saved_shaft_route
from .nether_gold import wearing_gold_armor
from .ocean_surface import SEA_SURFACE_Y
from .registry import register
from .sightline import Cell, block_cell, eye_pos, feet_pos, ray_clear_to_point, voxel_line_cells
from .terrain_scan import (
    OCCLUDED, READ_ONLY_TERRAIN_MAX_AGE_S, WATERLOGGABLE_OR_SNOW_PROPS,
    has_terrain_view, section_names, terrain_block,
)
from .voxel_cache import get_cached_blocks
from .world_memo import memo_for
from .workstations import can_reclaim_station

_ASCENT_STEP_BUDGET = 48
_MAX_ASCENT_STEPS = 128
_PROBE_S = 15.0
_RETRY_DELAYS = (45.0, 90.0, 120.0)
_STALL_MAX_Y_SPAN = 3
_STALL_RADIUS = 6
_RELOCATION_LIMIT = 6
_REPAIR_LIMIT = 2
_CLOSE_HOSTILE_DIST = 4.0
_SAFETY_RETRY_S = 15.0
# A return that climbs one or two treads and is interrupted again by the same
# nearby mob is still the same encounter; keep the streak instead of demanding
# an identical foot cell.
_SAFETY_REPEAT_S = 30.0
_ROCK_COVER = SOLID_SUPPORT | {OCCLUDED}
_REPAIR_ERRORS = steps.MOVE_ERRORS | mine_return._STEP_PLACE_ERRORS | {
    "replan", "missing_item", "missing_ingredients", "need_crafting_table", "inventory_full", "no_window", "no_recipe",
}


@dataclass(frozen=True, slots=True)
class _TreadBand:
    cell: Cell
    low_y: int
    high_y: int

    def contains(self, cell: Cell | None) -> bool:
        return (cell is not None and self.low_y <= cell[1] <= self.high_y
                and max(abs(cell[0] - self.cell[0]), abs(cell[2] - self.cell[2])) <= _STALL_RADIUS)

    def join(self, previous: _TreadBand) -> _TreadBand | None:
        low, high = min(self.low_y, previous.low_y), max(self.high_y, previous.high_y)
        if high - low <= _STALL_MAX_Y_SPAN:
            band = _TreadBand(self.cell, low, high)
            if band.contains(previous.cell):
                return band
        return None


@dataclass(slots=True)
class _Hold:
    cell: Cell | None
    reason: str
    blocks: dict = field(default_factory=dict)
    stock: tuple = ()
    placeable: int = 0
    hard: tuple[str, ...] = ()
    worksites: dict = field(default_factory=dict)
    failed_open: set[tuple[Cell, Cell]] = field(default_factory=set)
    landing: bool = False
    parked_at: float = 0.0
    retry_count: int = 0
    no_resupply: bool = False
    no_route_with_pick: bool = False
    stalled_band: _TreadBand | None = None
    cell_retry_at: float | None = None
    for_bypass: bool = False
    safety_return: bool = False
    inventory: dict = field(default_factory=dict)

    @property
    def retry_while_released(self) -> bool:
        # A failed open tread or a cell backoff can clear without a voxel edit.
        # Keep timed retries for these holds, but don't monopolize dispatch after the second failure.
        return (not self.safety_return and self.stalled_band is None and self.retry_count >= 1
                and (self.cell_retry_at is not None or bool(self.failed_open)
                     or not (self.no_resupply or self.no_route_with_pick)))

    @property
    def released(self) -> bool:
        if self.stalled_band is not None or self.retry_while_released:
            return True
        if self.cell_retry_at is not None:
            return False
        if self.no_resupply:
            return self.retry_count >= 1
        # An open tread can fail transiently even without a change to its voxels.
        limit = len(_RETRY_DELAYS) if self.failed_open else 1
        return self.no_route_with_pick and self.retry_count >= limit

    @property
    def retry_at(self) -> float:
        if self.stalled_band is not None:
            # Ignore in-band changes for one full backoff before allowing a fresh ascent.
            return self.parked_at + _RETRY_DELAYS[-1]
        planned = self.parked_at + _RETRY_DELAYS[min(self.retry_count, len(_RETRY_DELAYS) - 1)]
        return max(planned, self.cell_retry_at) if self.cell_retry_at is not None else planned

    def released_retry_due(self, now: float) -> bool:
        return self.released and now >= self.retry_at

    def error(self) -> EnvBlocked:
        return EnvBlocked(self.reason, missing_predicate="mine_exit_route", wake_on="cell_or_inventory_changed",
                          searched_volume=f"原路与 12 跳/32 站位内干燥通路、可达工位及最多 {steps.LEVEL_BYPASS_HOPS} 格换柱")


@dataclass(frozen=True, slots=True)
class _SafetyStop:
    cell: Cell
    at: float
    repeated: bool


@dataclass(slots=True)
class _Mine:
    scope: tuple
    hint: bool = False
    surface: Cell | None = None
    surface_confirmed_at: float | None = None
    pending: bool = False
    refuge_entry_y: int | None = None
    known: set[Cell] = field(default_factory=set)
    walked: set[Cell] = field(default_factory=set)
    reserved: set[tuple[int, int]] = field(default_factory=set)
    entries: set[tuple[int, int]] = field(default_factory=set)
    approaches: dict[Cell, Cell] = field(default_factory=dict)
    temporary: set[Cell] = field(default_factory=set)
    failed_steps: dict = field(default_factory=dict)
    failed_work: set = field(default_factory=set)
    hold: _Hold | None = None
    last_stalled_band: _TreadBand | None = None
    retry_cell: Cell | None = None
    retry_count: int = 0
    next_probe: float = 0.0
    probe_cell: Cell | None = None
    local_pick: tuple | None = None
    return_trip: tuple[Cell, tuple[steps.Step, ...], tuple[str, ...]] | None = None
    last_link_used: bool = False
    breach_rims: dict[tuple[int, int], int] = field(default_factory=dict)
    safety_stop: _SafetyStop | None = None


_MINES = WeakKeyDictionary()


def _scope(state):
    return state.world_scope(), state.st.get("server"), state.st.get("username")


def _mine(state, *, create=False):
    saved = _MINES.get(state)
    if saved is not None and saved.scope != _scope(state):
        del _MINES[state]
        saved = None
    if saved is None and create:
        saved = _MINES[state] = _Mine(_scope(state))
    return saved


def _position(st):
    if st.get("alive") is False or st.get("ready") is False or st.get("dimension_changing"):
        return None
    try:
        return feet_pos(st)
    except Replan:
        return None


def _rest_cell(st):
    pos = _position(st)
    if (pos is None or st.get("on_ground") is not True or abs(pos[1] - round(pos[1])) > 0.02
            or st.get("jumping") or st.get("held_controls")):
        return None
    return math.floor(pos[0]), round(pos[1]), math.floor(pos[2])


def _overworld(state):
    return state.world_scope()[0] == "overworld" and not state.is_in_sealed_shelter()


def _environment_unsafe(state, st):
    return (state.in_safe_mode or state.is_in_sealed_shelter() or steps.exit_environment_unsafe(state, st)
            or (steps.starving(st) and steps.starvation_exit_unsafe(st)))


def _in_flee_range(state, hostile):
    dist = hostile.get("dist")
    return _move_coordinate(dist) and 0 <= dist < effective_hostile_flee_dist(state, bare(hostile.get("name")))


def _near_return_hostile(state, st):
    hostile = safety_proximity_hostile(state, st)
    if not _in_flee_range(state, hostile):
        raw = st.get("nearest_hostile")
        if isinstance(raw, dict) and _in_flee_range(state, raw):
            card_hit("C-951", "返表沿用安全层过滤无威胁的最近敌怪")
        return {}
    name = bare(hostile.get("name"))
    day = st.get("is_day")
    if name == "spider" and not isinstance(day, bool) and _move_coordinate(tod := st.get("time_of_day")):
        day = not (state.config.night_start <= tod % 24000 < state.config.night_end)
    if name == "zombified_piglin" or (name == "piglin" and wearing_gold_armor(state)) or (name == "spider" and day is True):
        attacker = state.confirmed_hurt_entity()
        if not attacker or not _same_hostile(hostile, attacker):
            card_hit("C-951", "返表不因未致伤的中立猪灵或白天蜘蛛中断")
            return {}
    return hostile


def _needs_hostile_probe(hostile):
    name = bare(hostile.get("name"))
    return (hostile["dist"] >= _CLOSE_HOSTILE_DIST
            and name != "creeper" and name not in _RELOG_THROUGH_COVER_MOBS)


def _hostile_unsafe(state, st, *, ex=None):
    if not (hostile := _near_return_hostile(state, st)):
        return False
    if ex is None or not _needs_hostile_probe(hostile) or (pos := _position(st)) is None:
        return True
    mob = _ranged_threat_pos(ex, pos, hostile)
    if mob is None:
        return True
    if lower_melee_out_of_reach(state, st, {**hostile, "pos": mob}):
        card_hit("C-951", "实体观测确认纯近战怪在脚下不可达，继续返表")
        return False
    # Height alone does not stop arrows. Only observed full blocks count as cover.
    eye, aim = eye_pos(st), eye_pos(mob)

    def rock_only(cell):
        name = terrain.geometry_name(cell)
        return {"name": name if name in _ROCK_COVER else "air"}

    try:
        terrain = SkillTerrain(ex, voxel_line_cells(eye, aim))
        clear = ray_clear_to_point(ex, eye, aim, read_block=rock_only)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return True
    if clear:
        return True
    card_hit("C-951", "近敌眼线被整格岩体隔开，无伤继续返表")
    return False


def _unsafe(state, st, *, ex=None):
    return _environment_unsafe(state, st) or _hostile_unsafe(state, st, ex=ex)


def _hurt_blocks_exit(st, hurt):
    return hurt is not None and not (steps.starving(st) and steps.is_starvation_hurt(hurt))


def _danger(state, st, *, ex=None):
    hurt = state.get_recent_hurt(max_age_s=steps.HURT_WINDOW_S)
    return _hurt_blocks_exit(st, hurt) or _unsafe(state, st, ex=ex if hurt is None else None)


def _clear_surface(mine: _Mine) -> None:
    if mine.surface is not None:
        mine.surface = None
        card_hit("C-465", "下探或收到矿道信号，清除已确认露天邻域")


def _surface_exempt(mine: _Mine, cell: Cell) -> bool:
    if (surface := mine.surface) is None:
        return False
    x, y, z = cell
    sx, sy, sz = surface
    if mine.pending or mine.hint or y <= sy - 3:
        _clear_surface(mine)
        return False
    if cell == surface:
        return True
    if y >= sy - 1 and max(abs(x - sx), abs(z - sz)) <= 4:
        card_hit("C-465", "沿用矿口露天邻域，跳过旧矿道判定")
        return True
    return False


def reset_pending_return(state) -> bool:
    """Drop the active return and its probes without discarding route evidence."""
    # Death may already have changed scope; clear the stored attempt before its next lookup.
    mine = _MINES.get(state)
    if mine is None or not (mine.pending or mine.hint or mine.hold is not None
                            or mine.return_trip is not None or mine.probe_cell is not None):
        return False
    mine.pending = mine.hint = False
    mine.refuge_entry_y = None
    mine.hold = mine.return_trip = mine.probe_cell = None
    mine.last_stalled_band = None
    mine.safety_stop = None
    return True


def defer_pending_return(state) -> None:
    """Yield dispatch while retaining the mine latch, hold and route evidence."""
    if (mine := _mine(state)) is not None:
        mine.pending, mine.hint = False, True


def _outside_return_area(mine: _Mine, pos) -> bool:
    # Compare feet to tread centers. Entry columns have no Y; they only constrain XZ.
    x, y, z = pos
    x -= 0.5
    z -= 0.5
    nearest_xz_sq = nearest_sq = math.inf
    rise = 0.0
    for a, b, c in chain(mine.walked, mine.known):
        xz_sq = (x - a) ** 2 + (z - c) ** 2
        dy = y - b
        dist_sq = xz_sq + dy ** 2
        if dist_sq < 16 ** 2:
            return False
        nearest_xz_sq = min(nearest_xz_sq, xz_sq)
        if dist_sq < nearest_sq or (dist_sq == nearest_sq and dy < rise):
            nearest_sq, rise = dist_sq, dy
    if rise >= 16:
        return True
    return (nearest_xz_sq >= 24 ** 2
            and bool(mine.walked or mine.known or mine.entries)
            and all((x - a) ** 2 + (z - c) ** 2 >= 24 ** 2 for a, c in mine.entries))


def is_underground(state, *, ex=None, recorded_only: bool = False) -> bool:
    """Check the latched underground state or mine geometry, optionally ignoring depth alone."""
    st = state.st
    if (pos := _position(st)) is None or not _overworld(state):
        return False
    if mine := _mine(state):
        if mine.surface is not None and _surface_exempt(mine, block_cell(pos)):
            return False
        if mine.pending or mine.hint:
            if ex is not None and _outside_night_refuge(ex, state, mine, st, pos):
                reset_pending_return(state)
                card_hit("C-734", "夜间浅洞撤至露天海面或井口高度，清除返表状态")
                return False
            if _outside_return_area(mine, pos) and not mine_return.is_in_known_mine(state, pos):
                reset_pending_return(state)
                card_hit("C-707", "远离旧矿道且当前位置无地下证据，清除残留返表")
                return False
            return True
    # Relative height alone also matches open hillsides beside a shaft.
    return mine_return.is_in_known_mine(state, pos, recorded_only=recorded_only)


def remember_underground(state, *, refuge_entry_y: int | None = None) -> None:
    if _position(state.st) is not None and _overworld(state):
        mine = _mine(state, create=True)
        _clear_surface(mine)
        mine.hint = True
        mine.refuge_entry_y = refuge_entry_y
        mine.next_probe = 0.0


def return_pending(state) -> bool:
    return bool(_position(state.st) is not None and (mine := _mine(state)) and mine.pending)


def return_deferred(state, *, safety_return: bool = False) -> bool:
    if not ((mine := _mine(state)) and (hold := mine.hold) is not None and hold.released):
        return False
    cell = _rest_cell(state.st)
    same_site = hold.stalled_band.contains(cell) if hold.stalled_band is not None else hold.cell == cell
    if same_site and hold.released_retry_due(now := monotonic()):
        from ..loop import brake_ledger

        if not brake_ledger.area_banned(ReturnToSurface.name, state, now=now, safety_return=safety_return):
            return False
    return same_site


def landing_retry_remaining(state) -> float | None:
    mine = _mine(state)
    if mine and (hold := mine.hold) is not None and hold.landing:
        return max(0.0, hold.retry_at - monotonic())
    return _safety_retry_remaining(state, mine, state.st)


def route_retry_remaining(state) -> float | None:
    mine = _mine(state)
    if mine and (hold := mine.hold) is not None and not hold.landing and (
        not hold.released or hold.retry_while_released or hold.stalled_band is not None
    ):
        remaining = hold.retry_at - monotonic()
        if remaining > 0:
            return remaining
    return None


def _safety_retry_remaining(state, mine, st):
    if mine is None or (stop := mine.safety_stop) is None:
        return None
    remaining = stop.at + _SAFETY_RETRY_S - monotonic()
    if remaining <= 0:
        mine.safety_stop = None
        return None
    # A repeated stop is about the ongoing encounter, not one exact foot cell:
    # the ascent moved one or two treads and the mob is still in flee range.
    return remaining if stop.repeated and _near_return_hostile(state, st) else None


def safety_retry_remaining(state) -> float | None:
    """Remaining retreat after repeated near-hostile interruptions of one ascent."""
    return _safety_retry_remaining(state, _mine(state), state.st)


def confirmed_surface(state) -> Cell | None:
    """The verified exit in this world and life, unless a new underground signal superseded it."""
    if (mine := _mine(state)) is not None and not (mine.pending or mine.hint):
        return mine.surface
    return None


def surface_confirmation(state) -> tuple | None:
    """Identity of the last verified ascent, even if no planner tick ran underground."""
    if (mine := _mine(state)) is not None and mine.surface is not None and not (mine.pending or mine.hint):
        return mine.scope, mine.surface_confirmed_at
    return None


def has_surface_exemption(state, cell: Cell) -> bool:
    """Whether the observed foot cell is covered by the verified exit."""
    mine = _mine(state)
    return mine is not None and _surface_exempt(mine, cell)


def has_usable_pick(state) -> bool:
    return bool(steps.pick_stock(state))


def can_make_local_pick(state) -> bool:
    return bool(not state.inventory_dirty and (mine := _mine(state)) and mine.local_pick
                and mine.local_pick == (_rest_cell(state.st), state.inventory))


class _MissingVoxels(Replan):
    pass


def _sky_obstruction(ex, cell, *, force=True, max_rise=None, leaves_block=False, air_only=False):
    # §3.4.1 provides geometry, not a sky flag. Scan upward and stop at the first roof.
    x, y, z = cell
    lo = low = y + 2
    top = 320 if max_rise is None else min(320, y + max_rise + 1)
    client = ex.client
    use_sections = has_terrain_view(client)
    # A full surface column needs 16 sections; local tokens return after one second.
    token_wait_until = client.terrain_view.now() + 1.1 if use_sections else None  # card_hit: 无（仅调整等待上限）
    can_extend_wait = low < 128 and max_rise is None
    dimension = ex.state.st.get("dimension") if use_sections else None
    token_timed_out = False

    def note_token_timeout():
        nonlocal token_timed_out
        token_timed_out = True

    reason = "返表天空列读取区块段"
    used_batch = False
    while lo < top:
        span = 16 - lo % 16 if use_sections else 24
        hi = min(lo + span, top)
        cells = [(x, h, z) for h in range(lo, hi)]
        refresh = force and lo < low + 24
        if use_sections:
            names = section_names(client, cells, reason=reason, dimension=dimension, force=refresh,
                                  token_wait_until=token_wait_until,
                                  on_token_timeout=note_token_timeout if can_extend_wait else None)
            if token_timed_out and can_extend_wait:
                # A competing observer can take the tokens we just waited for.
                # Allow one more refill for the whole column before falling back.
                can_extend_wait = False
                token_wait_until += 1.0
                names = section_names(client, cells, reason=reason, dimension=dimension, force=refresh,
                                      token_wait_until=token_wait_until)
                if names:
                    card_hit("C-736", "返表天空列缺段，延长令牌窗口后补齐区块段证据")
            if names:
                card_hit("C-594", "返表天空列使用区块段验证净空与顶板")
            snapshots = {}
            if len(names) < len(cells):
                if client.supports("get_section") is False:
                    use_sections = False
                else:
                    missing = [p for p in cells if p not in names]
                    far = lo >= max(128, low + 24)
                    if not far and not used_batch:
                        used_batch = True
                        card_hit("C-734", "近空区块段不全，仅对缺格强刷一次逐格批读")
                        snapshots = client.get_blocks_batch(missing, use_cache=False, use_sections=False)
                    else:
                        # Unknown high cells are not air. Do not fan out beyond the one near batch.
                        if far:
                            card_hit("C-632", "远离近顶的高空段未观测完整，仅回退近期逐格缓存")
                        snapshots = client.get_blocks_batch(missing, cache_only=True,
                                                            max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S)
            blocks = (
                terrain_block(client, p, reason=reason, names=names, force=refresh,
                              need_props=WATERLOGGABLE_OR_SNOW_PROPS)
                if p in names else snapshots.get(p) or {} for p in cells
            )
        if not use_sections:
            snapshots = get_cached_blocks(ex, cells, force=refresh)
            blocks = (snapshots.get(p) or {} for p in cells)
        for p, block in zip(cells, blocks):
            if not steps.name(block):
                raise _MissingVoxels("返表天空列观测未完成")
            transparent = steps._pillar_air(block) if air_only else (steps.clear(block) or (
                not leaves_block and steps.dry(block) and steps.name(block).endswith("_leaves")
            ))
            if not transparent:
                return p
        lo = hi
    return None


def _open_cap_sky(ex, air, *, force=True):
    # The general scan starts above a player's head; start it at the cap's first air cell.
    try:
        return _sky_obstruction(ex, steps.above(air, -2), force=force, air_only=True) is None
    except _MissingVoxels:
        return False


def _surface_footing(ex, cell, blocks, *, require_sky=False):
    if steps._dry_gravity(blocks.get(steps.above(cell, -1), {})):
        if not steps.intact_gravity_footing(lambda cells: steps.read(ex, cells, force=True), cell, blocks):
            return False
        # This only confirms footing; callers still independently verify sky before clearing the mine latch.
        card_hit("C-1075", "落地于干燥且有实底的完整砂砾，不以破顶条件拒收脚格")
        return True
    return (steps.footing(cell, blocks, surface=True)
            and (not require_sky or _sky_obstruction(ex, cell) is None))


def _outside_night_refuge(ex, state, mine, st, pos):
    entry_y = mine.refuge_entry_y
    if entry_y is None:
        return False
    coastal_water = pos[1] >= SEA_SURFACE_Y - 1 and (st.get("in_water") or st.get("submerged"))
    if pos[1] < entry_y and not coastal_water:
        return False
    cell = block_cell(pos)
    try:
        if _sky_obstruction(ex, cell, max_rise=16) is not None:
            return False
    except _MissingVoxels:
        return False
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False
    current = _position(state.st)
    return (current is not None and block_cell(current) == cell and mine.scope == _scope(state)
            and not mine_return.is_in_known_mine(state, current, recorded_only=True))


def _pillar_exit(ex, state, st, cell, obstruction, known=()):
    """Prefer an exposed rim; a verified landing on the old route is also useful."""
    limit = min(steps.MAX_PILLAR_RISE, total_placeable(state) - steps.PILLAR_RESERVE, 317 - cell[1])
    if obstruction is not None:
        limit = min(limit, obstruction[1] - cell[1] - 3)
    if limit < steps.MIN_PILLAR_RISE or not steps.pillar_threat_clear(st):
        return None
    known_exit = None
    refreshed = set() if has_terrain_view(ex.client) else None
    for dest in steps.pillar_landings(ex, cell, limit, sky_open=obstruction is None, state=state):
        column = dest[::2]
        force = refreshed is None or column not in refreshed
        if refreshed is not None:
            if force:
                refreshed.add(column)
            else:
                card_hit("C-594", "搭柱同列更高落点复用天空快照，不强刷")
        try:
            if _sky_obstruction(ex, dest, force=force) is None:
                return dest
        except _MissingVoxels:
            pass
        if obstruction is not None and known_exit is None and dest in known:
            known_exit = dest
    return known_exit


def _cut_pillar_exit(ex, state, cell, limit, stock, known):
    for dest, cut_top in steps.cut_pillar_landings(
            ex, cell, limit, stock, state=state, sky_open=lambda air: _open_cap_sky(ex, air, force=False)):
        # Only full-height cuts may use a covered waypoint instead of a fresh sky scan.
        if dest[1] - cell[1] >= steps.CUT_PILLAR_MIN_RISE and dest in known:
            return dest, cut_top
        try:
            if _sky_obstruction(ex, dest) is None:
                return dest, cut_top
        except _MissingVoxels:
            pass
    return None


def _adjacent_pillar_route(guard, search, cell, known, tried_pillars, tried_cut_pillars):
    ex, state, st = guard.ex, guard.state, guard.state.st
    stock = steps.pick_stock(state)

    def viable(neighbor):
        column = neighbor[::2]
        try:
            obstruction = _sky_obstruction(ex, neighbor)
        except _MissingVoxels:
            return False
        if column not in tried_pillars and _pillar_exit(ex, state, st, neighbor, obstruction, known):
            return True
        if obstruction is None or column in tried_cut_pillars or state.inventory_dirty:
            return False
        limit = steps.cut_pillar_limit(state, neighbor, stock)
        return limit >= steps.MIN_PILLAR_RISE and _cut_pillar_exit(ex, state, neighbor, limit, stock, known) is not None

    return search.adjacent_pillar_route(cell, viable)


def _edge_footing(ex, st, cell, blocks):
    """Verify an already grounded stance whose center column has no floor."""
    support, feet, head = steps.stance_cells(cell)
    if (steps.name(blocks.get(support) or {}) not in ("air", "cave_air")
            or not all(steps.clear(blocks.get(p) or {}) for p in (feet, head))):
        return False
    x, _, z = feet_pos(st)
    # Positive overlap with the 0.6-wide box; touching a block face is not support.
    y = cell[1]
    neighbors = [(bx, y, bz)
                 for bx in range(math.floor(x - 0.3), math.ceil(x + 0.3))
                 for bz in range(math.floor(z - 0.3), math.ceil(z + 0.3))
                 if (bx, y, bz) != cell]
    if not neighbors:
        return False
    adjacent = steps.read(ex, [p for col in neighbors for p in steps.stance_cells(col)])
    return (any(steps.footing(col, adjacent, surface=True) for col in neighbors)
            and all(steps.clear(adjacent.get(p) or {}) for col in neighbors for p in (col, steps.above(col, 1))))


def _confirm(state, mine, cell, *, gravity=False):
    # Keep one verified anchor for nearby slopes, not the previous ascent's exclusions.
    _MINES[state] = _Mine(mine.scope, surface=cell, surface_confirmed_at=monotonic(), temporary=mine.temporary)
    mine_return.rebase_mine_trails_at_exit(state, cell)
    mine_return._PICK_WAITS.pop(state, None)
    card_hit("C-105", "实测干燥落脚及露天，解除地下门控")
    if gravity:
        card_hit("C-769", "落地并复核露天，允许以干燥有底的砂砾为返表落点")


def _remember_route(state, mine):
    for trail in mine_return.recorded_mine_waypoints(state):
        cells = tuple(map(block_cell, trail))
        mine.known.update(cells)
        mine.entries.add((cells[0][0], cells[0][2]))
        for back, cell in zip(cells, cells[1:]):
            mine.approaches.setdefault(cell, back)
    memo = memo_for(state)
    if shaft := memo.get_mine_shaft():
        x, y, z = shaft["entry"]
        dx, dz = shaft["heading"]
        if not shaft.get("route"):
            mine.known.update((x + i * dx, y - i, z + i * dz) for i in range(y - shaft["lowest_y"] + 1))
        # Load the inner routes first so a shared junction points toward the shaft mouth.
        for cells in (list(map(tuple, shaft.get("diamond_face", ()))),
                      list(map(tuple, shaft.get("diamond_spine", ()))), saved_shaft_route(shaft)):
            mine.known.update(cells)
            mine.approaches.update((cell, back) for back, cell in pairwise(cells))
        mine.known.add(tuple(shaft["lowest_pos"]))
        mine.entries.add((x, z))
        mine.entries.update((a, c) for a, _, c in shaft.get("seal_cells", ()))
    if (camp := memo.get_camp()) and (entry := camp.get("mine_entry")):
        x, _, z = block_cell(entry)
        mine.entries.add((x, z))
    mine.reserved.update((x, z) for x, _, z in mine.known)
    mine.reserved.update(mine.entries)


def _worksites(ex, state, st, hard, mine, *, for_bypass=False):
    return supply.Supply(ex, state, st, hard, mine.reserved, mine.failed_work,
                         entries=mine.entries, approaches=mine.approaches, for_bypass=for_bypass)


def _near_shaft(state, cell):
    """Height is a reason to observe, not evidence of an underground stance."""
    if not (shaft := memo_for(state).get_mine_shaft()):
        return False
    x, y, z = shaft["entry"]
    dx, dz = shaft["heading"]
    depth = y - cell[1]
    return (depth > 3 and cell[1] >= shaft["lowest_y"] - 1
            and abs(cell[0] - x - depth * dx) + abs(cell[2] - z - depth * dz) <= 4)


def _hold_changed(ex, state, st, cell, mine, hold):
    if hold.cell != cell:
        return True
    if hold.blocks:
        observed = steps.read(ex, tuple(hold.blocks))
        if steps.complete(hold.blocks, observed):
            def affords(pos, name, dry, no_dig):
                block = {"name": name, "diggable": not no_dig}
                return (dry and steps.clear(block),
                        dry and steps.floor(block) and name not in steps.MINE_WORKSTATION_FLOORS,
                        dry and steps._can_cut(pos, block) and
                        (name in steps._SOFT or steps.has_exit_pick(hold.stock, (name,))))

            for pos, old in hold.blocks.items():
                current = steps.fingerprint(observed[pos])
                if current != old and any(
                    a and not b for a, b in zip(affords(pos, *current), affords(pos, *old))
                ):
                    return True
    stock = steps.pick_stock(state)
    enough = (steps.has_bypass_pick_budget if hold.for_bypass else
              lambda picks: steps.has_exit_pick(picks, hold.hard))
    if enough(stock) and not enough(hold.stock):
        return True
    if (placeable := total_placeable(state)) > hold.placeable:
        known = mine.known | mine.walked
        landing = _pillar_exit(ex, state, st, cell, _sky_obstruction(ex, cell), known)
        if landing is not None and landing[1] - cell[1] > hold.placeable - steps.PILLAR_RESERVE:
            return True
    limit = steps.cut_pillar_limit(state, cell, stock)
    old_limit = min(hold.placeable - steps.CUT_PILLAR_RESERVE,
                    steps._pillar_pick_uses(hold.stock) - steps.PICK_RESERVE, 316 - cell[1])
    if limit > old_limit and limit >= steps.MIN_PILLAR_RISE:
        cut = _cut_pillar_exit(ex, state, cell, limit, stock, mine.known | mine.walked)
        if cut is not None and cut[0][1] - cell[1] > old_limit:
            return True
    if hold.worksites:
        station = _worksites(ex, state, st, hold.hard, mine, for_bypass=hold.for_bypass)
        work_changed = any((job := station.at(p, actual=p == cell)) is not None and job != old
                           for p, old in hold.worksites.items())
        return work_changed and station.complete
    return False


def observe_surface_return(ex, state) -> None:
    """Read-only wake probe for a parked return or an in-place craft candidate."""
    st = state.st
    mine = _mine(state)
    # A refuge exit is positional evidence, not permission to act during danger or in water.
    if mine and mine.refuge_entry_y is not None and not is_underground(state, ex=ex):
        return
    if (cell := _rest_cell(st)) is None or not _overworld(state) or _danger(state, st):
        return
    if mine and _surface_exempt(mine, cell):
        return
    unresolved = not is_underground(state)
    latched = mine and (mine.hint or mine.pending)
    if unresolved and not _near_shaft(state, cell):
        return
    if not unresolved and not latched and has_usable_pick(state):
        return
    if mine is None:
        mine = _mine(state, create=True)
    hold = mine.hold
    now = monotonic()
    if hold is not None and hold.landing and (hold.cell != cell or now >= hold.retry_at):
        # A landing hold has no route/inventory predicate. Retry even when the
        # probe below still cannot read or verify a dry stance.
        mine.hold = hold = None
        mine.next_probe = 0.0
        card_hit("C-517", "返表落点挂起换格或满45秒，重新允许返表")
    if now < mine.next_probe and mine.probe_cell == cell:
        return
    mine.next_probe, mine.probe_cell = now + _PROBE_S, cell
    timed_retry = hold is not None and (not hold.released or hold.retry_while_released)
    if hold is not None and (timed_retry or hold.stalled_band is not None) and now < hold.retry_at:
        mine.next_probe = min(mine.next_probe, hold.retry_at)
    pillar_retry = False
    try:
        if unresolved:
            if not mine_return.is_underground_in_mine(ex, state):
                return
            _clear_surface(mine)
            mine.hint = True
            card_hit("C-105", "低于井口且实测有矿道顶板，进入地下空间态")
        stance = steps.stance_cells(cell)
        blocks = steps.read(ex, stance)
        if not steps.complete(stance, blocks):
            return
        footing = steps.footing(cell, blocks)
        surface_footing = _surface_footing(ex, cell, blocks)
        edge = not surface_footing and _edge_footing(ex, st, cell, blocks)
        under_rim = cell[::2] in mine.breach_rims and cell[1] < mine.breach_rims[cell[::2]]
        if not under_rim and (surface_footing or edge) and _sky_obstruction(ex, cell) is None:
            fresh = state.refresh_status(ex.client, max_age_s=0)
            if (_rest_cell(fresh) != cell or mine.scope != _scope(state) or _danger(state, fresh)
                    or (edge and feet_pos(fresh) != feet_pos(st))):
                return
            if not edge:
                state.refresh_inventory(ex.client)
            if edge or _pillar_exit(ex, state, fresh, cell, None) is None:
                _confirm(state, mine, cell, gravity=surface_footing and steps._dry_gravity(blocks[stance[0]]))
                if edge:
                    card_hit("C-517", "挂起探测核验边缘邻格承重和露天，解除地下门控")
                return
            # Sky over the bottom of a trapped pit is not a surface landing.
            if hold is None:
                mine.pending = True
                return
            pillar_retry = True
        if hold is None:
            if not has_usable_pick(state) and footing and not state.inventory_dirty:
                station = _worksites(ex, state, st, (), mine)
                mine.local_pick = (cell, state.inventory) if station.at(cell, actual=True, existing_only=True) else None
            return
        if not (footing or edge or (surface_footing and steps._dry_gravity(blocks[stance[0]]))):
            return
        if hold.landing:
            mine.hold = None
            if edge:
                card_hit("C-539", "矿道边缘承重恢复，落点挂起提前解除")
            card_hit("C-517", "脚格恢复干燥承重，不等背包刷新即恢复返表")
            return
        # A failed attempt may itself change the fingerprint or finish one tread over.
        # Confirmed open sky can still release the hold above; do not re-dig this band yet.
        if hold.stalled_band is not None and now < hold.retry_at and hold.stalled_band.contains(cell):
            return
        state.invalidate_inventory()
        inv = state.refresh_inventory(ex.client)
        ready_inventory = not state.inventory_dirty and inv.get("ready") is not False and isinstance(inv.get("items"), list)
        if not ready_inventory:
            return
        changed = _hold_changed(ex, state, st, cell, mine, hold)
        if not changed and hold.retry_count and hold.inventory != inv:
            card_hit("C-1344", "返表挂起未新增可用退路，保留失败次数（C-886）")
        retry = (timed_retry and now >= hold.retry_at
                 and (pillar_retry or hold.no_resupply or has_usable_pick(state)))
    except _MissingVoxels:
        return
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return
    if (changed or retry) and mine.scope == _scope(state) and _rest_cell(state.st) == cell:
        mine.hold = None
        if hold.released:
            mine.pending = True
        if changed:
            mine.retry_cell, mine.retry_count = None, 0
            mine.failed_work.clear()
            card_hit("C-105", "原路、工位或补给证据变化，恢复返表")
        else:
            mine.retry_cell, mine.retry_count = cell, min(hold.retry_count + 1, len(_RETRY_DELAYS))
            for edge in tuple(mine.failed_steps):
                if cell in edge:
                    del mine.failed_steps[edge]
                elif edge in hold.failed_open:
                    # The alternate branch can leave the failed tread one or more dry hops behind.
                    del mine.failed_steps[edge]
                    card_hit("C-469", "退避到期，重新放行干燥回连可达的旧失败阶")
            card_hit("C-105", "返表挂起退避到期，重探脚格邻阶")


class _LandingUnavailable(Replan):
    pass


class _Guard:
    def __init__(self, ex, state, *, mine=None):
        self.ex, self.state = ex, state
        self.scope, self.hp, self.preempt = _scope(state), state.hp, ex._preempt_epoch
        self.hurt_seq = state.last_hurt_seq
        self.low_y: int | None = None
        self.high_y: int | None = None
        self.cut_tread = False
        self.unconfirmed_tread_digs = 0
        self._high_landings: set[Cell] = set()
        self.mine = mine
        self.last_cell = _rest_cell(state.st) if mine is not None else None
        self.breach_rims = {} if mine is None else mine.breach_rims
        self.landed_on_cap = False

    def sky_open(self, air):
        return _open_cap_sky(self.ex, air)

    def check(self, *, interrupted_by_hurt=False, force_network=False):
        state = self.state
        st = state.refresh_status(self.ex.client, max_age_s=0, force_network=force_network)
        hp = float(st.get("health", 20))
        loss = self.hp - hp
        hurt_seq = state.last_hurt_seq
        recent_hurt = state.get_recent_hurt(max_age_s=steps.HURT_WINDOW_S)
        hurt = loss > 0 or recent_hurt is not None or interrupted_by_hurt
        other_unsafe = (self.scope[0][0] != "overworld" or self.scope != _scope(state) or _position(st) is None
                        or self.ex._preempt_epoch != self.preempt or _environment_unsafe(state, st))
        hostile_unsafe = not other_unsafe and _hostile_unsafe(state, st, ex=None if hurt else self.ex)
        # An observation can overlap with an emergency preemption or a fresh hurt event.
        other_unsafe |= self.ex._preempt_epoch != self.preempt or self.scope != _scope(state)
        if not hurt and state.last_hurt_seq != hurt_seq:
            hurt = other_unsafe = True
        unsafe = other_unsafe or hostile_unsafe
        # Status can show the 1 HP tick before /events sees it. An explicit hurt
        # interruption needs both a matching event and a new loss, not an old tick.
        starvation_tick = (hurt and not unsafe and steps.starving(st) and loss <= steps.STARVATION_TICK_LIMIT
                           and (not interrupted_by_hurt or (loss > 0 and recent_hurt is not None
                                                           and hurt_seq != self.hurt_seq))
                           and (recent_hurt is None or steps.is_starvation_hurt(recent_hurt)))
        if unsafe or (hurt and not starvation_tick):
            self._record_safety_stop(st, hostile_only=hostile_unsafe and not other_unsafe and not hurt)
            cause = "hurt" if hurt else "death" if st.get("alive") is False else "safety"
            raise Replan("返表遇险，交还安全调度") from ApiError("interrupted", cause, {"cause": cause})
        if starvation_tick and loss > 0:
            card_hit("C-925", "已核验饥饿小额扣血，更新返表血量基线并继续")
        if (cell := _rest_cell(st)) is not None:
            # A safe tick between two hostile interrupts must not erase the
            # encounter streak; only movement updates the last known foot cell.
            self.last_cell = cell
        self.hp, self.hurt_seq = hp, hurt_seq
        return st

    def _record_safety_stop(self, st, *, hostile_only):
        if self.mine is None:
            return
        previous, self.mine.safety_stop = self.mine.safety_stop, None
        cell = _rest_cell(st) or self.last_cell or (previous.cell if previous is not None else None)
        if not hostile_only or cell is None:
            return
        now = monotonic()
        repeated = previous is not None and now - previous.at < _SAFETY_REPEAT_S
        self.mine.safety_stop = _SafetyStop(cell, now, repeated)
        if repeated:
            card_hit("C-951", "两次仅因敌怪中断返表，退避15秒")
            card_hit("C-1544", "短窗口内再次仅因近敌中断返表，记录 15s 退避")
        else:
            card_hit("C-1544", "仅因近敌中断返表，记录停止格等待连续判定")

    def landing(self):
        extended_delay = 0.30
        for delay in (0, 0.08, 0.12, 0.20, extended_delay):
            if delay:
                time.sleep(delay)
            st = self.check()
            if (cell := _rest_cell(st)) is None:
                continue
            blocks = steps.read(self.ex, steps.stance_cells(cell))
            if not steps.footing(cell, blocks):
                if _edge_footing(self.ex, st, cell, blocks):
                    card_hit("C-539", "落点中心悬空，已确认落地和干燥邻格承重，无需露天")
                elif not _surface_footing(self.ex, cell, blocks, require_sky=True):
                    continue
            self.landed_on_cap = steps._dry_gravity(blocks.get(steps.above(cell, -1), {}))
            if delay == extended_delay:
                card_hit("C-452", "原采样窗后确认干燥承重落脚，继续返表")
            if self.low_y is None or cell[1] < self.low_y:
                self.low_y = cell[1]
            if self.high_y is None or cell[1] > self.high_y:
                self.high_y = cell[1]
                self._high_landings.clear()
            # Same-cell recentering and retracing lower treads are not ascent progress.
            if cell[1] == self.high_y and cell not in self._high_landings:
                self._high_landings.add(cell)
                self.unconfirmed_tread_digs = 0
            return st, cell
        raise _LandingUnavailable("返表落点不稳：未确认干燥承重脚格")

    def recover_landing(self):
        """After landing checks fail, try one flat escape without reusing the old route."""
        st = self.check()
        if (cell := _rest_cell(st)) is None:
            return None
        x, y, z = cell
        neighbors = [(x + dx, y, z + dz) for dx, dz in steps.CARDINALS]
        blocks = steps.read(self.ex, [p for col in (cell, *neighbors) for p in steps.stance_cells(col)], force=True)
        if steps.footing(cell, blocks):
            return True
        # A grounded pose on an observed dry block outside the mine whitelist is
        # enough to step off, but not to start cutting. Never step from unknown support.
        if not steps.footing(cell, blocks, surface=True):
            return None
        footprint = nav_control._sweep(feet_pos(st))
        for dest in neighbors:
            lane = {cell[::2], dest[::2]}
            if (footprint <= lane and steps.footing(dest, blocks)
                    and not cell_action_blocked(self.state, "move_to", dest)):
                break
        else:
            return None
        point = steps.center(dest)

        def move():
            fresh = self.state.st  # guard.flow rechecked before entering the action.
            if _rest_cell(fresh) != cell or not nav_control._sweep(feet_pos(fresh)) <= lane:
                raise _LandingUnavailable("返表落点不稳：平移前脚格变化")
            card_hit("C-640", "矿道脚下不在承重名单，平移至已核验干燥邻格")
            return self.ex.move_to(pos=list(point), rng=0, timeout=4, retries=0, stop_on=steps.exit_stop_on(self.state))

        yield from self.flow(steps.action(
            "move_to", move, point, state=self.state, reason="mine_exit_landing_recovery"))
        return (_rest_cell(self.state.st) == dest
                and steps.footing(dest, steps.read(self.ex, steps.stance_cells(dest), force=True)))

    def flow(self, flow):
        with closing(flow):
            self.check()
            while True:
                try:
                    record = next(flow)
                except StopIteration as done:
                    return done.value
                tread_dig = (record.get("op") == "dig"
                             and record.get("reason") in ("mine_surface_tread", "mine_exit_last_link"))
                if (tread_dig and not self.cut_tread
                        and (dug := bare((record.get("result") or {}).get("dug"))) and dug not in AIR):
                    self.cut_tread = True
                yield record
                cause = (record.get("result") or {}).get("interrupted_by")
                if cause and cause != "hurt":
                    raise Replan("返表动作被抢占") from ApiError("interrupted", str(cause), {"cause": cause})
                self.check(interrupted_by_hurt=cause == "hurt")
                if tread_dig:
                    self.unconfirmed_tread_digs = (self.unconfirmed_tread_digs + 1
                                                  if record.get("error_code") == "dig_unconfirmed" else 0)
                    if self.unconfirmed_tread_digs >= 4:
                        card_hit("C-1181", "返表连续四次挖掘未确认，停止凿阶并复核位置")
                        # Give a pending server correction time to arrive before re-reading §3.1.
                        time.sleep(0.3)
                        self.check(force_network=True)
                        raise Replan("返表连续挖矿未确认，疑似服务端位置不同步")


def pack_mine_table(ex, state, table):
    """Pack a table placed by the current skill, not a reused or permanent station."""
    if not _overworld(state) or _danger(state, state.st):
        return False
    state.refresh_inventory(ex.client)
    if (state.inventory_dirty or state.inventory.get("empty_slots") == 0 or state.count("crafting_table")
            or any(state.count(plank) >= 4 for plank in mine_return._PLANK_INPUTS)):
        return False
    guard = _Guard(ex, state)
    st = guard.check()
    if (cell := _rest_cell(st)) is None or not mine_return.is_underground_in_mine(ex, state):
        return False
    table = block_cell(table)
    if not can_reclaim_station(state, "crafting_table", table, newly_placed=True, portable_table=True)[0]:
        return False
    faces = steps.faces(table)
    blocks = steps.read(ex, (*steps.stance_cells(cell), *faces))
    if (not steps.footing(cell, blocks) or not all(steps.dry(blocks[p]) for p in faces)
            or not supply._reachable(ex, st, table, blocks)):
        return False
    dug = yield from guard.flow(steps.action("dig", lambda: ex.dig(
        list(table), collect=True, stop_on=steps.exit_stop_on(state), retries=0), table,
        state=state, reason="pack_mine_table"))
    if not dug or not steps.clear(steps.read(ex, (table,))[table]):
        return False
    memo_for(state).remove_station("crafting_table", table, dimension=state.world_scope()[0])
    state.refresh_inventory(ex.client)
    if state.count("crafting_table") > 0:
        card_hit("C-474", "缺备用台和同种木板，离开井下工位前已回收自放工作台")
        return True
    return False


class _UseShortTread(Exception):
    pass


class _KnownRoute:
    """Movement-only adapter: the legacy helper cannot excavate or place blocks."""

    def __init__(self, guard, *, resuming):
        self.guard, self.client = guard, guard.ex.client
        self.resuming = resuming

    @property
    def _preempt_epoch(self):
        return self.guard.ex._preempt_epoch

    def control(self, **keys):
        self.guard.check()
        return self.guard.ex.control(**keys)

    def move_to(self, *, pos, rng, timeout=10, **kwargs):
        _, origin = self.guard.landing()
        target = block_cell(pos)
        if self.resuming:
            # Even an uphill target can make the long-range pathfinder descend first.
            card_hit("C-105", "续爬拒绝旧锚点长寻路，改核验相邻阶梯")
            raise _UseShortTread
        if rng == 0 and target == origin:
            pass  # The short-stair recovery can recenter in place.
        elif rng == 0 and mine_return._stair_edge(target, origin):
            checks = steps._transition(origin, target)
            if not steps._open_transition(origin, target, steps.read(self.guard.ex, checks, force=True)):
                raise Replan("记录矿梯的相邻踏格已不通") from ApiError("path_not_found", "blocked tread")
        elif target[1] <= origin[1] or sum(abs(origin[i] - target[i]) for i in (0, 2)) <= 1:
            raise _UseShortTread
        try:
            kwargs.setdefault("retries", 0)
            kwargs.setdefault("stop_on", steps.exit_stop_on(self.guard.state))
            return attempt_cell_action(self.guard.state, "move_to", target, lambda: self.guard.ex.move_to(
                pos=pos, rng=rng, timeout=min(timeout, 10), **kwargs))
        except (ApiError, Replan) as err:
            if failure(err)[0] not in steps.MOVE_ERRORS or mine_return._is_preemption(err):
                raise
            raise Replan(str(err)) from ApiError("path_not_found", str(err))


def _follow_checkpoint(guard, mine, cell):
    """Follow a saved flat approach only when it leads to a recorded ascent."""
    path = []
    seen = {cell}
    back = cell
    while ((dest := mine.approaches.get(back)) is not None and dest in mine.known
           and dest not in seen and mine_return._stair_edge(dest, back)):
        path.append(dest)
        seen.add(dest)
        back = dest
    if back[1] <= cell[1]:
        return None

    ex, state = guard.ex, guard.state
    st, current = guard.landing()
    for index, dest in enumerate(path):
        if current != cell or st.get("in_vehicle") or cell_action_blocked(state, "move_to", dest):
            break
        checks = steps._transition(cell, dest)
        if not steps._open_transition(cell, dest, steps.read(ex, checks)):
            break
        point = steps.center(dest)
        moved = yield from guard.flow(steps.action("move_to", lambda: ex.move_to(
            pos=list(point), rng=0, timeout=4, retries=0, stop_on=steps.exit_stop_on(state)),
            point, state=state, reason="return_checkpoint_shaft"))
        st, current = guard.landing()
        if not moved or current != dest:
            break
        if index == 0:
            card_hit("C-1006", "内存矿道为空，沿检查点保存的矿道确认一步返表落点")
        mine.walked.add(current)
        cell = current
    return st, current


def _follow_known(guard, mine, cell, *, resuming, ascent):
    if mine.approaches and next(mine_return.recorded_mine_waypoints(guard.state), None) is None:
        if (landing := (yield from _follow_checkpoint(guard, mine, cell))) is not None:
            return landing
    adapter = _KnownRoute(guard, resuming=resuming)
    try:
        with closing(guard.flow(mine_return.return_to_surface_from_mine(
                adapter, guard.state, max_climb_steps=0, walked_ascent=ascent))) as flow:
            for record in flow:
                yield record
                if (record.get("result") or {}).get("interrupted_by"):
                    continue  # Let guard.flow check the receipt; a partial move is not a verified waypoint.
                if record["op"] not in ("move_to", "mine_trail_step_confirmed") or (
                    record.get("reason") == "mine_trail_recenter"
                ):
                    continue  # A control receipt can precede the confirmed landing.
                current = guard.landing()[1]
                if record.get("error_code"):
                    if record.get("retry_trail"):
                        continue
                    break
                if record.get("retry_trail") and current[1] == cell[1]:
                    if current == cell:
                        continue
                    if mine_return._stair_edge(current, cell):
                        mine.approaches[current] = cell
                        mine.walked.add(current)
                        cell = current
                        continue
                if current[1] <= cell[1]:
                    # The helper closes here without resuming to record this hop.
                    if (ascent and ascent[-1] == cell and record.get("reason") == "return_mine_trail"
                            and current[1] == cell[1] and mine_return._stair_edge(current, cell)):
                        ascent.append(current)
                    break
                mine.approaches[current] = cell
                mine.walked.add(current)
                cell = current
    except _UseShortTread:
        pass
    return guard.landing()


def _last_link(ex, search, cell, stairs, station):
    """Require an open onward path, not just a recorded coordinate behind the wall."""
    for step in search.last_links(cell, stairs):
        dest = step.dest
        if (job := station.at(dest, existing_only=True)) and not job.place:
            return (step,), job
        if dest in search.known:
            try:
                if _sky_obstruction(ex, dest) is None:
                    return (step,), None
            except _MissingVoxels:
                pass
        for onward, path in search._open_paths(dest, max_hops=12, min_y=cell[1] - 1, avoid=cell):
            if onward in search.known and onward[1] > cell[1]:
                return (step, *path), None
            if (job := station.at(onward, existing_only=True)) and not job.place:
                return (step, *path), job
    return (), None


def surface_return_hold(state) -> EnvBlocked | None:
    if (mine := _mine(state)) and (hold := mine.hold) is not None:
        return hold.error()
    return None


def _park(mine, hold, *, retry_from=None):
    hold.parked_at = monotonic()
    # An ordinary retry still counts if it climbed to a new cell but found no exit there.
    if not hold.landing and (hold.cell == mine.retry_cell
                             or (not hold.safety_return and retry_from == mine.retry_cell)):
        hold.retry_count = mine.retry_count
    mine.hold, mine.next_probe = hold, hold.parked_at + _PROBE_S
    mine.probe_cell = hold.cell
    if hold.released:
        mine.pending, mine.hint = False, True
        if hold.stalled_band is not None:
            card_hit("C-718", "同片短阶两次开挖未净升，暂缓返表并释放地下调度")
        elif hold.retry_while_released or (hold.retry_count and hold.cell != mine.retry_cell):
            card_hit("C-1002", "第二次返表仍无安全退路，退避期间放行地下作业")
        elif hold.no_route_with_pick:
            card_hit("C-552", "余镐够用但同格重探无安全退路，放行地下调度")
        else:
            card_hit("C-474", "同格二次无补镐条件，释放调度，等待实证变化再返表")
    card_hit("C-105", "有证据的矿道返表挂起")
    raise hold.error()


@register
class ReturnToSurface(Skill):
    name = "return_to_surface"
    description = "沿已知矿道或安全短阶回到露天地面"
    verified = "live"
    goal = "mine_exit_route"
    cooldown_s = 1.0
    safety_return = False  # Set by the planner for a safety-critical ascent, not a model argument.

    @classmethod
    def blocked(cls, state):
        if not is_underground(state):
            return "不在已知地下矿道"
        mine = _mine(state)
        st = state.st
        if (_environment_unsafe(state, st) or _hurt_blocks_exit(st, state.get_recent_hurt(max_age_s=steps.HURT_WINDOW_S))
                or ((hostile := _near_return_hostile(state, st)) and not _needs_hostile_probe(hostile))):
            return "尚未确认安全落地"
        if _safety_retry_remaining(state, mine, st):
            return "返表遇敌短暂退避"
        # A probe-eligible enemy is checked by the guard before any ascent action.
        if mine and (hold := mine.hold) is not None:
            now = monotonic()
            if not (hold.released_retry_due(now) or (hold.landing and now >= hold.retry_at)):
                return hold.reason
        # An in-progress ascent may sample again, but cannot act without _Guard.landing().
        if not (mine and mine.pending) and _rest_cell(state.st) is None:
            return "尚未确认安全落地"
        return ""

    def run(self, ex, state):
        mine = _mine(state, create=True)
        resuming = mine.pending
        if mine.hold is not None and mine.hold.landing:
            card_hit("C-539", "落点等待已到期，重新采样，不依赖换格或路线变化")
            mine.hold = None
        elif mine.hold is not None and mine.hold.released_retry_due(monotonic()):
            if mine.hold.stalled_band is not None:
                card_hit("C-1343", "原 C-1315：同一返表区域退避到期且通过派发门控，重新核验出口")
            mine.hold = None
            card_hit("C-1340", "返表退避到期且已通过派发门控，保留失败路证并复检出口")
        _clear_surface(mine)
        mine.pending = True
        guard = _Guard(ex, state, mine=mine)
        try:
            try:
                yield from self._ascend(guard, mine, resuming=resuming)
            except _LandingUnavailable:
                recovered = yield from guard.recover_landing()
                if recovered is None:
                    recovered = yield from guard.flow(secure_footing(ex, state))
                if not recovered:
                    raise
                # Old plans may depend on the rejected foothold. Observe from scratch.
                yield from self._ascend(guard, mine, resuming=True)
        except _LandingUnavailable as err:
            _park(mine, _Hold(_rest_cell(state.st), str(err), landing=True))

    def _ascend(self, guard, mine, *, resuming):
        ex, state = guard.ex, guard.state
        previous_stall, mine.last_stalled_band = mine.last_stalled_band, None
        st, cell = guard.landing()
        start_cell = cell
        start_y = cell[1]
        ascent = [cell] if start_y <= DEEP_SHAFT_MAX_Y else []
        state.refresh_inventory(ex.client)
        _remember_route(state, mine)  # The legacy helper may prune return waypoints on failure.
        tried_known = False
        repairs = 0
        relocated = set()
        tried_pillars = set()
        tried_cut_pillars = set()
        allow_batch = True
        max_y = cell[1]
        used = stalled = 0

        def steps_left():
            return min(_MAX_ASCENT_STEPS - used, _ASCENT_STEP_BUDGET - stalled)

        def count_treads(landing, count=1):
            nonlocal used, stalled, max_y
            if used <= _ASCENT_STEP_BUDGET < used + count:
                card_hit("C-616", "净爬升重置停滞预算，本趟继续超过原 48 步")
            used += count
            if landing[1] > max_y:
                max_y, stalled = landing[1], 0
            else:
                stalled += count

        def exposed(dest):
            if dest[1] < mine.breach_rims.get(dest[::2], dest[1]):
                return False
            try:
                return _sky_obstruction(ex, dest, force=False) is None
            except _MissingVoxels:
                return False

        while True:
            mine.walked.add(cell)
            mine.reserved.add((cell[0], cell[2]))
            obstruction = _sky_obstruction(ex, cell)
            if not tried_known:
                tried_known = True
                for table in tuple(mine.temporary):
                    if not (yield from supply.recover_table(guard, table, mine.temporary)):
                        raise Replan("临时台尚未确认拆回")
                st, current = guard.landing()
                if obstruction is not None and current == cell:
                    st, current = yield from _follow_known(guard, mine, cell, resuming=resuming, ascent=ascent)
                if current != cell:
                    cell = current
                    count_treads(cell)
                    continue
            column = cell[::2]
            if column not in tried_pillars and (dest := _pillar_exit(ex, state, st, cell, obstruction, mine.known)):
                if not steps_left():
                    break
                tried_pillars.add(column)
                st, actual = yield from steps.execute_pillar(guard, cell, dest)
                if actual != cell:
                    cell = actual
                    count_treads(cell)
                    continue
            under_rim = column in mine.breach_rims and cell[1] < mine.breach_rims[column]
            if obstruction is None and column not in tried_pillars and not under_rim:
                st, landed = guard.landing()
                if landed != cell:
                    cell = landed
                    if not steps_left():
                        break
                    count_treads(cell)
                    continue
                _confirm(state, mine, cell, gravity=guard.landed_on_cap)
                remember_returned_shaft(ex, state, ascent, cell, scope=guard.scope[0], epoch=guard.preempt)
                yield rec("surface_confirmed", pos=list(cell))
                return
            if not steps_left():
                break
            search = steps.StepSearch(
                ex, mine.known, mine.walked, mine.failed_steps, mine.reserved, total_placeable(state), state=state,
                sky_open=lambda air: _open_cap_sky(ex, air, force=False),
            )
            if obstruction is not None:
                search.read((obstruction,))
            sand_ledge = obstruction is not None and guard.landed_on_cap and not has_usable_pick(state)
            route, job, batched = search.open_route(cell, batch=allow_batch,
                                                   surface_exit=exposed if sand_ledge else None)
            allow_batch = True
            if batched and len(route) <= steps_left():
                origin = cell
                st, cell = yield from steps.execute_run(guard, origin, route)
                if ascent and ascent[-1] == origin and cell == route[-1].dest:
                    ascent.extend(step.dest for step in route)
                count_treads(cell, len(route))
                # A failed batch is not evidence that the component treads fail.
                # Replan one individual tread from the observed landing.
                allow_batch = cell == route[-1].dest
                continue
            reconnect = search.open_route(cell, reconnect=True)[0] if not route and mine.known else ()
            if not (route or reconnect) and obstruction is not None and column not in tried_cut_pillars:
                tried_cut_pillars.add(column)
                stock = steps.pick_stock(state)
                limit = steps.cut_pillar_limit(state, cell, stock)
                if (limit >= steps.MIN_PILLAR_RISE and not state.inventory_dirty
                        and steps.pillar_threat_clear(st)
                        and (pillar := _cut_pillar_exit(ex, state, cell, limit, stock, mine.known))):
                    dest, cut_top = pillar
                    tried_pillars.add(column)
                    st, cell = yield from steps.execute_pillar(guard, cell, dest, cut_top=cut_top)
                    # Rebuild StepSearch even on a same-cell failure: the roof may have changed.
                    continue
            if not route and steps.pillar_threat_clear(st):
                route = _adjacent_pillar_route(guard, search, cell, mine.known, tried_pillars, tried_cut_pillars)
            station = None
            hard = ()
            need_pick = False
            for_bypass = False
            reserve = steps.PICK_RESERVE
            last_link = False
            if not route:
                stock = steps.pick_stock(state)
                candidates = () if reconnect else search.new_stairs(cell, stock)
                ready = next((step for step in candidates if not step.hard or steps.has_exit_pick(stock, step.hard)), None)
                if ready is not None:
                    route = (ready,)
                else:
                    hard = candidates[0].hard if candidates else ()
                    need_pick = not steps.has_exit_pick(stock, hard)
                    if need_pick and repairs < _REPAIR_LIMIT:
                        station = _worksites(ex, state, st, hard, mine)
                        job = station.at(cell, actual=True)
                    if job is None:
                        if reconnect:
                            route = reconnect
                            card_hit("C-1004", "开凿前优先走已核验的回连路接旧矿梯")
                        elif station is not None:
                            route, job, _ = search.open_route(cell, reconnect=True, worksite=station.at)
                            if route:
                                card_hit("C-105", "沿核验短路回连补镐工位" if job else "沿核验短路回连上行阶梯")
                if not route and job is None and (trip := mine.return_trip) is not None and trip[0] == cell:
                    mine.return_trip = None
                    if steps.capable_picks(stock, trip[2]):
                        route = trip[1]
                if not route and job is None:
                    route = next(((step,) for step in candidates if steps.capable_picks(stock, step.hard, reserve=0)), ())
                    if route:
                        reserve = 0
                        card_hit("C-105", "无回连和可用台位，允许耗用余镐完成一阶")
                    elif stock and len(relocated) < _RELOCATION_LIMIT:
                        route = search.relocate_for_stairs(cell, stock, relocated, min_y=cell[1] - 2)
                        if route:
                            card_hit("C-105", "死角沿干燥短路换柱后开新阶")
                        elif not need_pick or steps.has_exit_pick(stock, ()):
                            route = search.bypass_for_stairs(cell, stock, relocated, entries=mine.entries)
                            if route and route[0].level_escape:
                                if breach := search.surface_breach(cell, stock):
                                    route = breach
                                else:
                                    card_hit("C-616", "八格内无可登阶，沿已验干燥平巷换柱脱顶")
                            elif route:
                                card_hit("C-552", "无干燥回连，平挖换到可登阶的干燥柱")
                                if len(route) > 4:
                                    card_hit("C-616", "平绕超过原三格探测范围后接上新阶")
                        if len(route) > 1:
                            endpoint = route[-1] if route[0].level_escape else route[-2]
                            relocated.add(endpoint.dest)
                            if len(relocated) == 4:
                                card_hit("C-616", "继续第四次干燥换柱")
                if not route and job is None:
                    route = search.surface_breach(cell, stock)
                if (not route and job is None and not need_pick and not hard
                        and len(relocated) < _RELOCATION_LIMIT and not steps.has_bypass_pick_budget(stock)):
                    # A pick that covers one tread can still be too worn to cut a whole bypass.
                    need_pick = for_bypass = True
                    if repairs < _REPAIR_LIMIT:
                        station = _worksites(ex, state, st, hard, mine, for_bypass=True)
                        job = station.at(cell, actual=True)
                        if job is None and station.item:
                            route, job, _ = search.open_route(cell, reconnect=True, worksite=station.at)
                if not route and job is None and station is not None and not mine.last_link_used:
                    route, job = _last_link(ex, search, cell, candidates, station)
                    if route:
                        mine.last_link_used = last_link = True
                if not route and job is None and not stock:
                    route = next(((step,) for step in search.bare_stairs(candidates, max_rock=steps.BARE_STAIR_MAX_ROCK)), ())
                    if route:
                        last_link = True
                        card_hit("C-1636", "无镐且无可用工位，选取未记录的单阶徒手出口")
                        card_hit("C-1637", "徒手开阶不占用一次性回连额度")
            route_start = cell
            for step in route:
                if not steps_left():
                    break
                origin = cell
                if not search.allows(origin, step):
                    count_treads(origin)
                    job = None
                    break
                if step.dest[1] > origin[1] and not (step.cuts or step.pad):
                    step = search.with_takeoff_roof(origin, step, steps.pick_stock(state))
                try:
                    cell, reason = yield from steps.execute_step(
                        guard, origin, step, mine.reserved, reserve=reserve,
                        last_link=last_link and origin == route_start, safety_return=self.safety_return)
                    st, actual = guard.landing()
                except _LandingUnavailable:
                    steps.remember_failure(ex, origin, step, mine.failed_steps)
                    raise
                count_treads(actual)
                if reason is None and actual == cell == step.dest:
                    if ascent and ascent[-1] == origin:
                        ascent.append(cell)
                    mine.walked.add(cell)
                    mine.approaches[cell] = origin
                    if step.cuts or step.pad:
                        card_hit("C-105", "应急开阶后核验实际落点")
                    continue
                cell, job = actual, None
                steps.remember_failure(ex, origin, step, mine.failed_steps)
                yield rec("mine_tread_failed", origin=list(origin), target=list(step.dest), pos=list(cell),
                          reason=reason or "短阶未落到目标格")
                break
            if job is not None and steps_left():
                if route and hard and not last_link:
                    visited = (route_start, *(step.dest for step in route[:-1]))
                    mine.return_trip = cell, tuple(steps.Step(p) for p in reversed(visited)), hard
                state.invalidate_inventory()
                state.refresh_inventory(ex.client)
                if station.covered():
                    if not route:
                        count_treads(cell)
                    card_hit("C-105", "到工位复核已有够用镐，略过合成")
                    continue
                repairs += 1
                try:
                    yield from supply.craft_pick(guard, cell, job, station, mine.temporary)
                    if for_bypass:
                        card_hit("C-889", "常规短阶和平绕均不可用时补造石镐，重新搜索平绕")
                    card_hit("C-105", "到达安全工位并确认替换镐入包")
                except (ApiError, Replan) as err:
                    if (job.table in mine.temporary or mine_return._is_preemption(err)
                            or failure(err)[0] not in _REPAIR_ERRORS):
                        raise
                    mine.failed_work.add((cell, job))
                    yield rec("mine_exit_supply_failed", pos=list(cell), reason=str(err))
                st, cell = guard.landing()
                if not route:
                    count_treads(cell)
            if route or job is not None:
                continue
            work = "无需补镐" if not need_pick else "无已核验可用工位" if station else "已用完本轮补镐预算"
            remaining = "、".join(f"{item}={left if left is not None else '未知'}" for item, left in steps.pick_stock(state))
            reason = f"矿道返表受阻：无安全回连或可登短阶；工位：{work}；余镐：{remaining or '无'}（硬块 {len(hard)}）"
            observed = not state.inventory_dirty and steps.complete(search.blocks, search.blocks)
            no_resupply = observed and station is not None and station.complete and not station.can_place
            stalled_band = None
            if (guard.cut_tread and cell[1] <= start_y and guard.low_y is not None and guard.high_y is not None
                    and guard.high_y - guard.low_y <= _STALL_MAX_Y_SPAN):
                band = _TreadBand(cell, guard.low_y, guard.high_y)
                stalled_band = band.join(previous_stall) if previous_stall is not None else None
                mine.last_stalled_band = stalled_band or band
                if stalled_band is not None:
                    reason += "；同片短阶往返未净升，暂缓返表"
            _park(mine, _Hold(cell, reason, {p: steps.fingerprint(b) for p, b in search.blocks.items()},
                              stock=tuple(steps.pick_stock(state)), placeable=total_placeable(state), hard=hard,
                              worksites=station.checked if station else {}, inventory=state.inventory,
                              failed_open=search.failed_open, no_resupply=no_resupply,
                              no_route_with_pick=observed and not need_pick, stalled_band=stalled_band,
                              cell_retry_at=next_cell_retry(state, search.blocks), for_bypass=for_bypass,
                              safety_return=self.safety_return), retry_from=start_cell)
        raise Replan("地下矿道尚未返表，从已核验落点继续")
