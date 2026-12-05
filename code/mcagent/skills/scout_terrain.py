"""Sparse outer-ring surface observations for ScoutIsland's saturated land scan."""
from __future__ import annotations

import math
from time import monotonic

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, safety_proximity_hostile
from . import nav, nav_control
from .base import failure, rec
from .items import bare, is_clear_space
from .mining import CARDINALS
from .night_shelter import hostile_clear, is_night_shelter_window, safe_for_night_work
from .reach_check import _ROUTE_ERRORS, _reported_failure
from .sightline import block_cell, foot_center
from .supply_route import place_one_cell_bridge
from .terrain_scan import OCCLUDED, has_terrain_view, section_names, terrain_blocks
from .world_memo import memo_for

_RADII = (14, 20, 26)
_RAYS = tuple((math.cos(i * math.tau / 8), math.sin(i * math.tau / 8)) for i in range(8))
_STAND_OFFSETS = (2, 0, -2, -4, -6, -10, -14, -18)
_CLEARANCE_OFFSETS = frozenset(dy + h for dy in _STAND_OFFSETS for h in (0, 1))
_COLUMN_OFFSETS = tuple(sorted(_CLEARANCE_OFFSETS | {dy - 1 for dy in _STAND_OFFSETS}))
_WOOD_SCOUT_RANGE = 64


def sample_outer_land(client, cache, origin, *, dimension, radius, ground_types) -> list[dict]:
    """Scan sampled outer columns without treating missing section evidence as clear."""
    ox, oy, oz = origin
    fy = math.floor(oy)
    columns = [
        (math.floor(ox + d * ux), math.floor(oz + d * uz))
        for d in _RADII if d <= radius for ux, uz in _RAYS
    ]
    cells = [(x, fy + dy, z) for x, z in columns for dy in _COLUMN_OFFSETS]
    reason = "侦察饱和地表外环净空与落脚地材"
    terrain = has_terrain_view(client)
    names = {}
    if terrain:
        names = section_names(
            client, cells, dimension=dimension, reason=reason,
            token_wait_until=client.terrain_view.now() + 1.1,
            on_token_wait=lambda: card_hit("C-823", "外环地表预取区块段短等令牌回补"),
        )
        terrain = client.supports("get_section") is not False

    point_cells = cells
    if terrain:
        # Missing section evidence stays unknown; only snow needs point state here.
        if any(cell not in names for cell in cells):
            card_hit("C-823", "外环地表区块段缺格保留未知，不逐格补查")
        point_cells = [cell for cell in cells if names.get(cell) == "snow" and cell[1] - fy in _CLEARANCE_OFFSETS]
    blocks = terrain_blocks(
        client, point_cells,
        cache=cache, dimension=dimension, names={}, require_snapshot=True, reason=reason,
    )

    def clear(cell):
        return is_clear_space(blocks.get(cell, names.get(cell)))

    candidates, hidden_floors = [], []
    for x, z in columns:
        for dy in _STAND_OFFSETS:
            y = fy + dy
            floor = (x, y - 1, z)
            name = bare(blocks[floor].get("name")) if floor in blocks else names.get(floor, "")
            if (name == OCCLUDED or name in ground_types) and clear((x, y, z)) and clear((x, y + 1, z)):
                candidates.append((floor, name))
                if name == OCCLUDED:
                    hidden_floors.append(floor)

    hidden = terrain_blocks(client, hidden_floors, cache=cache, dimension=dimension,
                            names={}, require_snapshot=True, reason=reason) if hidden_floors else {}
    land = []
    for floor, name in candidates:
        if name == OCCLUDED:
            name = bare(hidden.get(floor, {}).get("name"))
        if name in ground_types:
            land.append({"name": name, "pos": list(floor)})
    return land


def wood_search_daylight(state, st):
    from ..loop.context import is_daytime

    return is_daytime(state) is True and not is_night_shelter_window(st)


def wood_wait_for_day():
    card_hit("C-1587", "夜间无可用原木，先避险，天亮再外出找树")
    return EnvBlocked("缺木，先避夜，天亮再外出找树", missing_predicate="daylight_wood_search",
                      searched_volume="夜间可安全采集范围", wake_on="day")


def safe_wood_stance(state, st):
    hostile = safety_proximity_hostile(state, st)
    return (state.world_scope()[0] == "overworld" and wood_search_daylight(state, st)
            and st.get("ready") is True and st.get("alive") is True and st.get("on_ground") is True
            and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire",
                                            "is_sleeping", "dimension_changing"))
            and not (state.in_safe_mode or state.safety_intent or state.active_escape_intent
                     or state.is_in_sealed_shelter() or state.get_in_wall() is not None
                     or state.get_recent_hurt(max_age_s=3))
            and safe_for_night_work(state, st, clear_dist=12)
            and (not hostile or hostile_clear({**st, "nearest_hostile": hostile}, 12)))


def dry_land_waypoint(ex, state, pos, direction, waterline, *, left, excluded, segment_clear):
    """Pick an observed dry endpoint; let the pathfinder route around obstacles to it."""
    ux, uz = direction
    y = math.floor(pos[1])
    candidates = []
    columns = set()
    for dx, dz in ((ux, uz), ((ux - uz) * _RAYS[1][0], (ux + uz) * _RAYS[1][0]),
                   ((ux + uz) * _RAYS[1][0], (uz - ux) * _RAYS[1][0]), (-uz, ux), (uz, -ux)):
        for length in (10, 6, 3):
            reach = min(length, left)
            x, z = math.floor(pos[0] + dx * reach), math.floor(pos[2] + dz * reach)
            if (x, z) in columns or not 2 <= math.hypot(x + 0.5 - pos[0], z + 0.5 - pos[2]) <= left:
                continue
            columns.add((x, z))
            target = (x + 0.5, y, z + 0.5)
            if not segment_clear(pos, target) or waterline.toward(pos, target) is not None:
                continue
            candidates.extend(cell for dy in (0, 1, -1, 2, -2, -3)
                              if (cell := (x, y + dy, z)) not in excluded)
    if not candidates:
        return None
    return nav._stand_waypoint(ex, state, state.world_scope()[0], candidates,
                               reason="定向探路核验短程干地落点")


def bridge_water_gap(ex, state, pos, direction, *, segment_clear):
    """Only bridge a one-block water gap with two verified banks."""
    if not state.count("cobblestone"):
        return None
    x, y, z = block_cell(pos)
    ux, uz = direction
    for dx, dz in sorted(CARDINALS, key=lambda d: -(d[0] * ux + d[1] * uz)):
        dest = foot_center((x + 2 * dx, y, z + 2 * dz))
        if dx * ux + dz * uz <= 0 or not segment_clear(pos, dest):
            continue
        if (yield from place_one_cell_bridge(ex, state, (x + dx, y - 1, z + dz), gap_kind="water")):
            card_hit("C-1587", "陆路受水沟阻隔，确认一格垫桥后继续走陆地")
            return dest
    return None


def scout_for_wood(ex, state, st, *, direction, observe):
    """Search along one bearing in bounded dry hops; stop as soon as usable wood is observed."""
    from ..loop.wood_migration import Waterline

    if not nav_control.on_dry_ground(ex, st):
        return False

    pos = last_scan = st["pos"]
    memo = memo_for(state)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    waterline = Waterline(ex, state, scope[0], radius=14)
    excluded = {block_cell(pos)}
    deadline = monotonic() + 60
    distance = 0.0
    stalls = 0

    def segment_clear(here, target):
        return not memo.crosses_void_edge(here, target)

    def check():
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("找树被安全层抢占或世界变化")
        if is_night_shelter_window(st):
            raise wood_wait_for_day()
        if not safe_wood_stance(state, st):
            raise Replan("找树途中站位或安全状态变化")

    for hop in range(14):
        if _WOOD_SCOUT_RANGE - distance < 2 or deadline - monotonic() < 2:
            break
        check()
        dest = dry_land_waypoint(ex, state, pos, direction, waterline, left=min(11, _WOOD_SCOUT_RANGE - distance),
                                 excluded=excluded, segment_clear=segment_clear)
        if dest is None and hop == 0:
            # Coast or cliff directly ahead: pick a different bearing before committing the leg.
            direction = -direction[0], -direction[1]
            dest = dry_land_waypoint(ex, state, pos, direction, waterline, left=11, excluded=excluded,
                                     segment_clear=segment_clear)
        if dest is None:
            break
        st = state.refresh_status(ex.client, max_age_s=0)
        check()
        if not st.get("pos") or block_cell(st["pos"]) != block_cell(pos):
            raise Replan("找树规划期间脚格变化")
        remaining = deadline - monotonic()
        if remaining < 2:
            break
        excluded.add(block_cell(dest))
        args = dict(pos=dest, rng=0, timeout=min(6, remaining), retries=0,
                    stop_on=("hurt", "death"))
        if hop == 0:
            card_hit("C-1587", "附近无树，外出找树")
        try:
            result = ex.move_to(**args)
        except Replan as err:
            _reported_failure(err, _ROUTE_ERRORS)
            yield rec("move_to", reason="wood_search", error_code=failure(err)[0], **args)
        else:
            yield rec("move_to", result, reason="wood_search", **args)
            if result.get("interrupted_by") or result.get("dimension_changed"):
                raise Replan("找树移动被安全层抢占或世界变化")
        st = state.refresh_status(ex.client, max_age_s=0)
        check()
        after = st["pos"]
        if block_cell(after) == block_cell(pos):
            stalls += 1
            if stalls >= 3:
                break
            continue
        stalls = 0
        if not nav_control.on_dry_ground(ex, st):
            raise Replan("找树途中未确认干地落脚")
        excluded.add(block_cell(after))
        distance += math.hypot(after[0] - pos[0], after[2] - pos[2])
        pos = after
        memo.mark_grid_visited(pos, dimension=scope[0])
        if math.hypot(pos[0] - last_scan[0], pos[2] - last_scan[2]) >= 6:
            last_scan = pos
            if observe(st):
                return True
    return last_scan != pos and observe(st)
