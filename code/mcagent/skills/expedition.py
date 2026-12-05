"""Bounded overworld recon: radar or least-visited bearing, with dry hops and boat lanes."""
from __future__ import annotations

import math
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, State
from .base import Param, Skill, failure, rec
from .expedition_water import cross_water
from .field import _is_safe_support, scan_blocks, scan_entities, settle_local_status
from .items import NAV_FAIL_CODES, STONE_OR_BETTER_PICKS, bare, is_clear_space
from .lava_safety import (
    LAVA_BLOCKS, UNVERIFIED_LAVA_BUFFER, lava_buffer_cells, lava_buffer_clear, lava_buffer_snapshot,
)
from .mine_return import is_in_known_mine
from .mining import matches_fluid
from .nav_control import _sweep, control_step_to
from .night_shelter import hostile_clear
from .registry import register
from .sightline import block_cell, eye_to_block_dist, feet_pos, foot_center
from .survival_food import FOOD_RESERVE_LOW_WATER, inventory_food_restore
from .voxel_cache import get_cached_blocks, voxel_cache_for
from .world_memo import memo_for

VILLAGE_HANDOFF = 32
VILLAGE_APPROACH_RADIUS = 96
_VILLAGE_RADAR_RADIUS = 128
_VILLAGE_CENTER_BLOCKS = frozenset({"bell", "lectern", "hay_block"})
_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_CLOCKWISE = ((1, 0), (0, 1), (-1, 0), (0, -1))
_SECTOR_COOLDOWN_S = 180.0
_SectorDeadlines = dict[tuple[tuple[int, int], tuple[int, int]], float]
_SECTOR_COOLDOWNS: WeakKeyDictionary[State, tuple[tuple[str, int, int], _SectorDeadlines]] = WeakKeyDictionary()
_DISTANCE, _LEG, _HOP = 288, 48, 12
# A directed village trip can spend one full 288m expedition and still hand off at 32m.
VILLAGE_TRAVEL_RADIUS = _DISTANCE + VILLAGE_HANDOFF
_MIN_SURFACE_Y = 58
_MOVE_MISSES = (*NAV_FAIL_CODES, "timeout")
_STOP_ON = ("hurt", "death")
_METALS = ("iron", "diamond", "netherite")
_PICKS = tuple(f"{metal}_pickaxe" for metal in _METALS)
_ARMOR = tuple(f"{metal}_{part}" for metal in _METALS for part in ("helmet", "chestplate", "leggings", "boots"))
_BLOCKS = {"hay_block": "village", "bell": "village", "crying_obsidian": "ruined_portal",
           "white_banner": "pillager_outpost", "white_wall_banner": "pillager_outpost"}
_ENTITIES = {"villager": "village", "iron_golem": "village", "pillager": "pillager_outpost", "allay": "pillager_outpost"}
_STRUCTURES = tuple(dict.fromkeys(_BLOCKS.values()))


def _horizontal(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def village_lead(state, st, memo=None, *, max_distance=_VILLAGE_RADAR_RADIUS,
                 block_category=None, include_blocked=False):
    """Prefer a usable fixed village fingerprint in radar range, not proof of a land route."""
    if bare(st.get("dimension")) != "overworld" or not st.get("pos"):
        return None
    memo = memo_for(state) if memo is None else memo
    nearest = center = None
    nearest_dist = center_dist = math.inf
    for cell, block in memo.landmarks_with_block("village"):
        distance = eye_to_block_dist(st, cell)
        if distance > max_distance or (not include_blocked and memo.is_blocked(cell, category=block_category)):
            continue
        if distance < nearest_dist:
            nearest, nearest_dist = cell, distance
        if (not include_blocked and distance <= _VILLAGE_RADAR_RADIUS and distance < center_dist
                and block in _VILLAGE_CENTER_BLOCKS):
            center, center_dist = cell, distance
    if center is not None and center != nearest:
        card_hit("C-1101", "越过更近的村庄线索，优先锚定固定村心方块")
        return center
    return nearest


def village_lead_distance(state, st, memo=None, *, max_distance=_VILLAGE_RADAR_RADIUS):
    village = village_lead(state, st, memo, max_distance=max_distance)
    return eye_to_block_dist(st, village) if village is not None else None


def _day_and_food(state, st):
    tod = st.get("time_of_day")
    daylight = st.get("is_day") is True if tod is None else (
        type(tod) in (int, float) and tod % 24000 < 11000 and st.get("is_day") is not False
    )
    return (daylight and not st.get("thundering") and st.get("food", 0) >= 14
            and inventory_food_restore(state) >= FOOD_RESERVE_LOW_WATER)


def _safe(state, st):
    return (st.get("ready") is True and st.get("alive") is True and bare(st.get("dimension")) == "overworld"
            and st.get("health", 0) >= 14 and hostile_clear(st, 12)
            and not (state.in_safe_mode or state.get_recent_hurt(max_age_s=3)
                     or any(st.get(flag) for flag in ("in_lava", "on_fire", "submerged"))))


def _dry_stance(state, st):
    return (st.get("on_ground") is True and not st.get("in_water") and not st.get("in_vehicle")
            and not state.is_in_sealed_shelter() and (pos := feet_pos(st))[1] >= _MIN_SURFACE_Y
            and not is_in_known_mine(state, pos, recorded_only=True))


def _dry_support(block):
    return _is_safe_support(bare(block.get("name"))) and not matches_fluid(block)


def _below(cell):
    x, y, z = cell
    return x, y - 1, z


def _known_bad_support(state, st):
    cell = _below(block_cell(feet_pos(st)))
    cached = voxel_cache_for(state).peek_block(cell, dimension=st["dimension"])
    if cached:
        return not _dry_support(cached)
    # Live terrain can answer before dispatch. Background snapshots have no terrain view;
    # an unknown block defers to run's point check rather than proving dry footing.
    view = state.terrain_view
    return view is not None and (name := view.name(cell)) is not None and not _is_safe_support(bare(name))


def _sector_deadlines(state, scope):
    entry = _SECTOR_COOLDOWNS.get(state)
    if entry is None or entry[0] != scope:
        entry = _SECTOR_COOLDOWNS[state] = (scope, {})
    deadlines = entry[1]
    now = monotonic()
    for key in [key for key, until in deadlines.items() if until <= now]:
        del deadlines[key]
    return deadlines


def _launch_chunk(pos):
    x, _, z = block_cell(pos)
    return x // 16, z // 16


def _cooled_sectors(deadlines, pos):
    chunk = _launch_chunk(pos)
    now = monotonic()
    return {d for d in _CARDINALS if deadlines.get((chunk, d), -math.inf) > now}


def _radar_hint(memo, pos, cooled):
    def accept(cell):
        if abs(cell[1] - pos[1]) > 16 or memo.is_blocked(cell):
            return False
        dx, dz = cell[0] - pos[0], cell[2] - pos[2]
        if cooled and max(_CARDINALS, key=lambda d: dx * d[0] + dz * d[1]) in cooled:
            card_hit("C-1209", "跳过起点区块仍在冷却方位内的远征雷达线索")
            return False
        return True

    return memo.query_unvisited_radar_direction(pos, accept=accept)


def _compass_target(pos, direction):
    return pos[0] + direction[0] * _DISTANCE, pos[1], pos[2] + direction[1] * _DISTANCE


def _compass(memo, pos, cooled):
    visited = memo.visited_grid_cells()
    spawn = memo.get_spawn() or pos
    x, _, z = pos

    def rank(direction):
        dx, dz = direction
        visits = sum((math.floor(x + dx * d) // 32, math.floor(z + dz * d) // 32) in visited
                     for d in range(32, _DISTANCE + 1, 32))
        end = _compass_target(pos, direction)
        return visits, -_horizontal(spawn, end)

    ranked = sorted(_CARDINALS, key=rank)
    for direction in ranked:
        if direction not in cooled:
            if direction != ranked[0]:
                card_hit("C-1209", "罗盘避开起点区块仍在冷却的首选方位")
            return _compass_target(pos, direction)
    return None


def _dry_lane(ex, state, origin, direction, length):
    """Observe consecutive dry treads, stopping at the first two-block drop."""
    x, _, z = origin
    dx, dz = direction
    previous = origin
    treads = []
    start = 1
    while start <= length:
        y = previous[1]
        columns = [(x + dx * i, z + dz * i) for i in range(start, min(start + 4, length + 1))]
        blocks = get_cached_blocks(ex, [(cx, y + dy, cz) for cx, cz in columns + [(previous[0], previous[2])]
                                        for dy in (-3, -2, -1, 0, 1, 2)], state=state)

        def clear(cell):
            block = blocks.get(cell, {})
            return bare(block.get("name")) != "void_air" and is_clear_space(block) and not matches_fluid(block)

        if previous == origin and not _dry_support(blocks.get(_below(origin), {})):
            return treads
        for cx, cz in columns:
            for height in (y, y + 1, y - 1, y - 2):
                cell = cx, height, cz
                if height < _MIN_SURFACE_Y or not _dry_support(blocks.get(_below(cell), {})):
                    continue
                if height > y and not clear((previous[0], y + 2, previous[2])):
                    continue
                if not all(clear((cx, cy, cz)) for cy in range(height, max(y, height) + 2)):
                    continue
                if is_in_known_mine(state, (cx + .5, height, cz + .5), recorded_only=True):
                    card_hit("C-258", "地表走廊剔除已知矿道踏步")
                    continue
                previous = cell
                treads.append(cell)
                break
            else:
                return treads
            start += 1
            if height == y - 2:
                return treads  # Reobserve at the landing before walking farther.
            if height != y:
                break  # Recenter the next strip on the new elevation.
    return treads


def _lava_checked_lane(ex, state, pos, treads):
    """Use only the verified prefix; nearby lava limits it to one controlled tread."""
    start = pos
    buffers = []
    for tread in treads:
        end = foot_center(tread)
        dx, dz = end[0] - start[0], end[2] - start[2]
        length = math.hypot(dx, dz)
        low, high = sorted((math.floor(start[1]), tread[1]))
        buffers.append({cell for x, z in _sweep(start, dx / length, dz / length, length)
                        for y in range(low, high + 1) for cell in lava_buffer_cells((x, y, z))})
        start = end
    # One extra ring detects lava just outside the no-walk buffer, where a
    # pathfinder's lateral detour would be unsafe even on a clear straight lane.
    buffered = set().union(*buffers)
    nearby = {(x + dx, y, z + dz) for x, y, z in buffered for dx in (-1, 0, 1) for dz in (-1, 0, 1)}
    names = {cell: bare(block.get("name")) for cell, block in lava_buffer_snapshot(ex, state, nearby).items()}
    guarded = any(name in LAVA_BLOCKS for name in names.values())
    origin = goal = block_cell(pos)
    takes_drop = False
    for cell, buffer in zip(treads, buffers):
        if any(names.get(c, "") in UNVERIFIED_LAVA_BUFFER for c in buffer):
            card_hit("C-1230", "岩浆缓冲带或未观测格阻断远征干地扫掠")
            break
        takes_drop = cell[1] == goal[1] - 2
        goal = cell
        if guarded:
            break
    return (goal, takes_drop, guarded) if goal != origin else None


def _discover(ex, state, pos, memo, known, *, scan):
    if scan:
        scope = state.world_scope()
        blocks = scan_blocks(ex, state, tuple(_BLOCKS), radius=40, limit=32, verify=False)["blocks"]
        entities = (scan_entities(ex, state, tuple(_ENTITIES), radius=40, limit=16)["entities"]
                    if callable(getattr(ex.client, "get_entities", None)) else ())
        if state.world_scope() != scope:
            raise Replan("远征扫描期间世界会话变化")
        for rows, fingerprints, source in ((blocks, _BLOCKS, "block"), (entities, _ENTITIES, "entity")):
            for row in rows:
                name = bare(row.get("name"))
                if (kind := fingerprints.get(name)) and abs(pos[1] - row["pos"][1]) <= 16:
                    memo.record_landmark(kind, row["pos"], meta={source: name, "radar": True})
    for kind, previous in known.items():
        if any(_horizontal(pos, cell) <= 128 and abs(pos[1] - cell[1]) <= 16 and not memo.is_blocked(cell)
               and all(_horizontal(cell, old) > 32 for old in previous) for cell in memo.landmarks(kind)):
            card_hit("C-258", f"远征登记新结构 {kind} 并交权")
            return True
    return False


@register
class OverworldExpedition(Skill):
    name, goal = "overworld_expedition", "explore:overworld:{destination}"
    description = "沿未访方位远征，或安全接近已知村庄"
    params = {"destination": Param(str, "远征意图", default="frontier", choices=("frontier", "village"))}
    cooldown_s = 90.0

    @classmethod
    def blocked(cls, state, *, destination=None):
        st = state.snapshot()
        if not _safe(state, st) or not st.get("pos") or not _dry_stance(state, st):
            return "远征需站在主世界安全干燥地表"
        if not any(state.count(pick) for pick in _PICKS):
            if not any(state.count(armor) for armor in _ARMOR):
                return "远征需铁级镐或铁级护甲"
            if destination != "village" and not any(state.count(pick) for pick in STONE_OR_BETTER_PICKS):
                # The unbound menu check must admit a village-only loadout, not frontier travel.
                if destination is not None or (village_lead_distance(state, st) or 0) <= VILLAGE_HANDOFF:
                    return "沿未访方位远征需铁级镐，或铁级护甲及石级镐"
        if not _day_and_food(state, st):
            return "远征需安全白昼及充足的随身口粮"
        if _known_bad_support(state, st):
            card_hit("C-258", "脚下已观测为树冠或非安全承重，拦截远征派发")
            return "远征脚下不是安全干地支撑"
        return ""

    def can_start(self, state):
        destination = self.args["destination"]
        if self.blocked(state, destination=destination):
            return False
        if destination == "village":
            # A remembered village beyond radar range is still a valid directed trip.
            distance = village_lead_distance(
                state, state.snapshot(), max_distance=VILLAGE_TRAVEL_RADIUS,
            )
            return (distance or 0) > VILLAGE_HANDOFF
        return True

    def run(self, ex, state):
        state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        destination = self.args["destination"]
        if reason := self.blocked(state, destination=destination):
            raise Replan(reason)
        scope, st = state.world_scope(), state.snapshot()
        start = pos = feet_pos(st)
        floor = _below(block_cell(start))
        if not _dry_support(get_cached_blocks(ex, (floor,), state=state, force=True).get(floor, {})):
            card_hit("C-258", "现场复核未确认远征起点的干地承重")
            raise EnvBlocked("远征脚下不是安全干地支撑", missing_predicate="expedition_route",
                             searched_volume="当前脚下承重格", wake_on="cell_or_inventory_changed")
        memo = memo_for(state)
        seen = memo.biomes() | {bare(st.get("biome")).strip().lower()}
        known = {kind: memo.landmarks(kind) for kind in _STRUCTURES}
        used = {block_cell(pos)}
        village = (
            village_lead(state, st, memo, max_distance=VILLAGE_TRAVEL_RADIUS)
            if destination == "village" else None
        )
        short_approach = directed_village = False
        if destination == "village":
            if village is None:
                raise Replan("村庄远征缺少可用地标")
            distance = eye_to_block_dist(st, village)
            if distance <= VILLAGE_HANDOFF:
                return
            short_approach = distance <= VILLAGE_APPROACH_RADIUS
            directed_village = True
            if distance > _VILLAGE_RADAR_RADIUS:
                card_hit("C-1517", "定向交易目标派出远距赴村远征")

        def record_biome(st, point):
            memo.mark_grid_visited(point)
            biome = bare(st.get("biome")).strip().lower()
            memo.record_biome(biome, pos=point, observed_at=state.status_at)

        def survey(st, point, *, scan):
            record_biome(st, point)
            discovered = _discover(ex, state, point, memo, known, scan=scan)
            if directed_village:
                if not short_approach and (memo.biomes() - seen):
                    card_hit("C-1517", "远距赴村途中发现新群系仍先完成已知村庄")
                return False  # Record other discoveries, but finish the known-village visit first.
            if found_biomes := memo.biomes() - seen:
                card_hit("C-258", f"远征到访新群系 {', '.join(sorted(found_biomes))} 并交权")
                return True
            return discovered

        def safe(st):
            if state.world_scope() != scope or not _safe(state, st):
                return False
            if st.get("in_vehicle"):
                # Record water biomes en route, but finish landing before handing off.
                record_biome(st, feet_pos(st))
            return _day_and_food(state, st)

        if survey(st, pos, scan=True):
            return
        traveled = detour = 0.0
        scan_at = _LEG

        def finish_at_blockage(point, reason, volume):
            displacement = _horizontal(start, point)
            if max(traveled, displacement) >= _LEG:
                card_hit("C-258", "已推进至少一段，遇地形阻断正常交权")
                return
            if traveled == 0 and displacement < 4:
                card_hit("C-850", "远征零推进且离起点不足 4 格，改为定时冷却")
                raise EnvBlocked(reason, missing_predicate="expedition_route", searched_volume=volume,
                                 wake_on="cooldown", retry_after_s=max(45.0, self.cooldown_s))
            raise EnvBlocked(reason, missing_predicate="expedition_route", searched_volume=volume, wake_on="chunk_moved")

        deadlines = _sector_deadlines(state, scope) if destination == "frontier" else {}
        cooled = _cooled_sectors(deadlines, pos)
        hint = _radar_hint(memo, pos, cooled) if not village else None
        target = village or (hint.pos if hint else _compass(memo, pos, cooled))
        if target is None:
            card_hit("C-1209", "起点区块所有方位仍在冷却，本趟不重探")
            return finish_at_blockage(pos, "远征起点各罗盘方位仍在冷却", "当前起点区块")

        def check_origin(hop_start):
            st = state.refresh_status(ex.client, max_age_s=0)
            if safe(st) and _dry_stance(state, st) and block_cell(feet_pos(st)) == hop_start:
                return st
            if traveled and state.world_scope() == scope and _safe(state, st) and _dry_stance(state, st):
                return None  # Dusk or low food on dry ground; hand control back immediately.
            raise Replan("远征落脚或安全条件已变")

        def settle_hop():
            st = settle_local_status(ex, state)
            if state.world_scope() != scope or not _safe(state, st):
                raise Replan("远征移动后安全条件已变")
            if not _dry_stance(state, st):
                # No new movement from an unverified stance. A short return to the shaft
                # mouth can cross a chunk boundary, so a regional wake is too early here.
                card_hit("C-258", "移动后仍未确认安全干地，交还安全层并暂缓远征")
                raise EnvBlocked("远征移动后不在安全干地", missing_predicate="expedition_route",
                                 searched_volume="移动后复核落脚", wake_on="cooldown",
                                 retry_after_s=self.cooldown_s)
            return st

        water_tried = set()
        for _ in range(48):
            hop_start = block_cell(pos)
            launch = destination == "frontier" and not traveled
            remaining = math.ceil(_DISTANCE - traveled)
            dx, dz = target[0] - pos[0], target[2] - pos[2]
            directions = sorted(_CARDINALS, key=lambda d: -(dx * d[0] + dz * d[1]))
            for i, direction in enumerate(directions):
                forward = dx * direction[0] + dz * direction[1]
                if forward < -1 or (launch and direction in cooled):
                    continue
                length = min(remaining, _HOP, max(1, round(forward)))
                treads = _dry_lane(ex, state, hop_start, direction, length)
                if (before := check_origin(hop_start)) is None:
                    return
                lane = _lava_checked_lane(ex, state, feet_pos(before), treads) if treads else None
                if lane is None:
                    if ((i == 0 or (i == 1 and not village))
                            and not (launch and direction in water_tried)):
                        if launch:
                            water_tried.add(direction)
                        if (yield from cross_water(ex, state, direction, safe=safe, avoid_lava=True)):
                            st = settle_hop()
                            if i == 1:
                                card_hit("C-1209", "远征第二探测方向确认双岸并完成渡水")
                            break
                    continue
                cell, takes_drop, guarded = lane
                # A short sideways start should open a tread in the original
                # heading. Otherwise try it later as its own full sector.
                if cell in used or (launch and i > 0 and forward < 1
                                    and not _dry_lane(ex, state, cell, directions[0], 1)):
                    continue
                dest = foot_center(cell)
                if guarded:
                    if takes_drop:
                        card_hit("C-1230", "岩浆附近不以寻路跨越两格落差")
                        continue  # The short-control primitive cannot verify a two-block drop.
                    card_hit("C-1230", "远征靠近岩浆，改为单格守卫短控")
                    yield from control_step_to(
                        ex, state, dest, sneak=cell[1] == hop_start[1], max_steps=2,
                        protected_fn=lambda p: not lava_buffer_clear(ex, state, (tuple(p),)),
                        stop_on=lambda: _STOP_ON,
                    )
                else:
                    try:
                        receipt = ex.move_to(pos=dest, rng=.4, timeout=8, retries=0, stop_on=_STOP_ON)
                    except Replan as exc:
                        code, _ = failure(exc)
                        if code not in _MOVE_MISSES:
                            raise
                        yield rec("move_to", pos=dest, error_code=code, purpose="expedition_dry_lane")
                    else:
                        yield rec("move_to", receipt, pos=dest, purpose="expedition_dry_lane")
                        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                            raise Replan("远征步行被中断")
                st = settle_hop()
                actual = feet_pos(st)
                landed = block_cell(actual)
                if (landed != hop_start and (guarded or landed != cell)
                        and not lava_buffer_clear(ex, state, ((x, landed[1], z) for x, z in _sweep(actual)))):
                    raise Replan("移动后的落脚未确认避开岩浆缓冲带")
                if landed != hop_start:
                    if landed == cell:
                        if takes_drop:
                            card_hit("C-258", "复核落点支撑与净空后下行两格")
                        if i > 0 and length < 4:
                            card_hit("C-258", "主向受阻，短步侧绕坡坎")
                    break
            else:
                if launch:
                    check_origin(hop_start)
                    primary = directions[0]
                    deadlines[(_launch_chunk(pos), primary)] = monotonic() + _SECTOR_COOLDOWN_S
                    cooled.add(primary)
                    card_hit("C-1209", f"零推进的远征方位 {primary} 冷却 {_SECTOR_COOLDOWN_S:g} 秒")
                    index = _CLOCKWISE.index(primary)
                    alternatives = _CLOCKWISE[index + 1:] + _CLOCKWISE[:index]
                    if (bearing := next((d for d in alternatives if d not in cooled), None)) is not None:
                        target, hint = _compass_target(pos, bearing), None
                        card_hit("C-1209", f"首段受阻，从 {primary} 顺时针切换远征方位到 {bearing}")
                        continue
                return finish_at_blockage(pos, "远征未找到连续干地或两岸可验证的水道", "沿远征方位短程路探")

            after = feet_pos(st)
            shift, landed = _horizontal(pos, after), block_cell(after)
            if shift < .5 or landed in used:
                return finish_at_blockage(after, "远征未能推进到新的落脚点", "已验证的短程落脚")
            if not traveled:
                if short_approach:
                    card_hit("C-978", "短程赴村护送沿核验路线开始推进")
                card_hit("C-258", "远征沿雷达线索推进" if hint or village else "远征沿未访罗盘方位推进")
            traveled += shift
            used.add(landed)
            if survey(st, after, scan=traveled >= scan_at and _day_and_food(state, st)):
                return
            if village and eye_to_block_dist(st, village) <= VILLAGE_HANDOFF:
                card_hit("C-258", "已经进入村庄交易近场")
                return
            if traveled >= _DISTANCE or not _day_and_food(state, st):
                return
            if traveled >= scan_at:
                scan_at = traveled + _LEG
                if not village and (next_hint := _radar_hint(memo, after, _cooled_sectors(deadlines, after))):
                    if next_hint != hint:
                        target, hint, detour = next_hint.pos, next_hint, 0.0
                        card_hit("C-258", "远征分段转向新的雷达线索")
            if not village and _horizontal(after, target) <= 3:
                target, hint, detour = _compass(memo, after, _cooled_sectors(deadlines, after)), None, 0.0
                if target is None:
                    return finish_at_blockage(after, "远征起点各罗盘方位仍在冷却", "当前起点区块")
            elif _horizontal(after, target) >= _horizontal(pos, target) - .1 * shift:
                detour += shift
                if detour >= 24:
                    return finish_at_blockage(after, "远征绕行未能恢复朝目标推进", "连续 24 格绕行")
            else:
                detour = 0.0
            pos = after
        return finish_at_blockage(pos, "远征用完短段移动预算且未有效外扩", "最多 48 段步行与渡水")
