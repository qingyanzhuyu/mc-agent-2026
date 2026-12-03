"""Bounded overworld recon: radar or least-visited bearing, with dry hops and boat lanes."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .expedition_water import cross_water
from .field import _is_safe_support, scan_blocks, scan_entities
from .items import NAV_FAIL_CODES, STONE_OR_BETTER_PICKS, bare, is_clear_space
from .mine_return import is_in_known_mine
from .night_shelter import hostile_clear
from .registry import register
from .sightline import block_cell, eye_to_block_dist, feet_pos
from .survival_food import FOOD_RESERVE_LOW_WATER, inventory_food_restore
from .voxel_cache import get_cached_blocks
from .world_memo import memo_for

VILLAGE_HANDOFF = 32
_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DISTANCE, _LEG, _HOP = 288, 48, 12
_MOVE_MISSES = (*NAV_FAIL_CODES, "timeout")
_METALS = ("iron", "diamond", "netherite")
_PICKS = tuple(f"{metal}_pickaxe" for metal in _METALS)
_ARMOR = tuple(f"{metal}_{part}" for metal in _METALS for part in ("helmet", "chestplate", "leggings", "boots"))
_BLOCKS = {"hay_block": "village", "bell": "village", "crying_obsidian": "ruined_portal",
           "white_banner": "pillager_outpost", "white_wall_banner": "pillager_outpost"}
_ENTITIES = {"villager": "village", "iron_golem": "village", "pillager": "pillager_outpost", "allay": "pillager_outpost"}
_STRUCTURES = tuple(dict.fromkeys(_BLOCKS.values()))


def _horizontal(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def village_lead(state, st, memo=None):
    """Closest usable overworld lead in radar range, not proof of a land route."""
    if bare(st.get("dimension")) != "overworld" or not st.get("pos"):
        return None
    memo = memo_for(state) if memo is None else memo
    return min((pos for pos in memo.landmarks("village")
                if eye_to_block_dist(st, pos) <= 128 and not memo.is_blocked(pos)),
               key=lambda pos: eye_to_block_dist(st, pos), default=None)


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
            and not state.is_in_sealed_shelter() and (pos := feet_pos(st))[1] >= 58
            and not is_in_known_mine(state, pos))


def _compass(memo, pos):
    visited = memo.visited_grid_cells()
    spawn = memo.get_spawn() or pos
    x, y, z = pos

    def rank(direction):
        dx, dz = direction
        visits = sum((math.floor(x + dx * d) // 32, math.floor(z + dz * d) // 32) in visited
                     for d in range(32, _DISTANCE + 1, 32))
        end = (x + dx * _DISTANCE, y, z + dz * _DISTANCE)
        return visits, -_horizontal(spawn, end)

    dx, dz = min(_CARDINALS, key=rank)
    return x + dx * _DISTANCE, y, z + dz * _DISTANCE


def _dry_lane(ex, state, origin, direction, length):
    """Find the last contiguous dry tread, permitting one-block steps only."""
    x, y, z = origin
    dx, dz = direction
    previous = origin
    for start in range(1, length + 1, 4):
        columns = [(x + dx * i, z + dz * i) for i in range(start, min(start + 4, length + 1))]
        blocks = get_cached_blocks(ex, [(cx, y + dy, cz) for cx, cz in columns + [(previous[0], previous[2])]
                                        for dy in (-2, -1, 0, 1, 2)], state=state)

        def dry(cell):
            block = blocks.get(cell, {})
            return {} if (block.get("properties") or {}).get("waterlogged") in (True, "true") else block

        def clear(cell):
            block = dry(cell)
            return bare(block.get("name")) != "void_air" and is_clear_space(block)

        def support(cell):
            return _is_safe_support(bare(dry(cell).get("name")))
        if previous == origin and not support((x, y - 1, z)):
            return None

        for cx, cz in columns:
            y = previous[1]
            for height in (y, y + 1, y - 1):
                if (height > y and not clear((previous[0], y + 2, previous[2]))) or (
                    height < y and not clear((cx, y + 1, cz))
                ):
                    continue
                if support((cx, height - 1, cz)) and clear((cx, height, cz)) and clear((cx, height + 1, cz)):
                    previous = cx, height, cz
                    break
            else:
                return previous if previous != origin else None
        y = previous[1]
    return previous if previous != origin else None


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
    description = "沿未访方位远征，安全渡水，发现群系或地标即交权"
    params = {"destination": Param(str, "远征意图", default="frontier", choices=("frontier", "village"))}
    cooldown_s = 90.0

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if not _safe(state, st) or not st.get("pos") or not _dry_stance(state, st):
            return "远征需站在主世界安全干燥地表"
        if not any(state.count(pick) for pick in _PICKS) and not (
            any(state.count(armor) for armor in _ARMOR) and any(state.count(pick) for pick in STONE_OR_BETTER_PICKS)
        ):
            return "远征需铁级镐，或已有铁级护甲及石级镐"
        return "" if _day_and_food(state, st) else "远征需安全白昼及充足的随身口粮"

    def can_start(self, state):
        if self.blocked(state):
            return False
        if self.args["destination"] == "village":
            st = state.snapshot()
            return (village := village_lead(state, st)) is not None and eye_to_block_dist(st, village) > VILLAGE_HANDOFF
        return True

    def run(self, ex, state):
        state.refresh_status(ex.client, max_age_s=0)
        state.refresh_inventory(ex.client)
        if reason := self.blocked(state):
            raise Replan(reason)
        scope, st = state.world_scope(), state.snapshot()
        start = pos = feet_pos(st)
        memo = memo_for(state)
        seen = memo.biomes() | {bare(st.get("biome")).strip().lower()}
        known = {kind: memo.landmarks(kind) for kind in _STRUCTURES}
        used = {block_cell(pos)}
        village = village_lead(state, st, memo) if self.args["destination"] == "village" else None
        if self.args["destination"] == "village" and village is None:
            raise Replan("村庄远征缺少可用地标")

        def record_biome(st, point):
            memo.mark_grid_visited(point)
            biome = bare(st.get("biome")).strip().lower()
            memo.record_biome(biome, pos=point, observed_at=state.status_at)

        def survey(st, point, *, scan):
            record_biome(st, point)
            discovered = _discover(ex, state, point, memo, known, scan=scan)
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
        hint = memo.query_unvisited_radar_direction(pos)
        if hint and (abs(hint.pos[1] - pos[1]) > 16 or memo.is_blocked(hint.pos)):
            hint = None
        target = village or (hint.pos if hint else _compass(memo, pos))
        traveled = detour = 0.0
        scan_at = _LEG
        for _ in range(48):
            hop_start = block_cell(pos)
            remaining = math.ceil(_DISTANCE - traveled)
            dx, dz = target[0] - pos[0], target[2] - pos[2]
            directions = sorted(_CARDINALS, key=lambda d: -(dx * d[0] + dz * d[1]))
            for i, direction in enumerate(directions):
                forward = dx * direction[0] + dz * direction[1]
                if forward < -1:
                    continue
                length = min(remaining, _HOP, max(4, round(forward)))
                cell = _dry_lane(ex, state, hop_start, direction, length)
                st = state.refresh_status(ex.client, max_age_s=0)
                if not safe(st) or not _dry_stance(state, st) or block_cell(feet_pos(st)) != hop_start:
                    if traveled and state.world_scope() == scope and _safe(state, st) and _dry_stance(state, st):
                        return  # Dusk or low food on dry ground; hand control back immediately.
                    raise Replan("远征落脚或安全条件已变")
                if cell is None:
                    if i == 0 and (yield from cross_water(ex, state, direction, safe=safe)):
                        break
                    continue
                if cell in used:
                    continue
                dest = (cell[0] + .5, cell[1], cell[2] + .5)
                try:
                    receipt = ex.move_to(pos=dest, rng=.4, timeout=8, retries=0, stop_on=("hurt", "death"))
                except Replan as exc:
                    code, _ = failure(exc)
                    if code not in _MOVE_MISSES:
                        raise
                    yield rec("move_to", pos=dest, error_code=code, purpose="expedition_dry_lane")
                else:
                    yield rec("move_to", receipt, pos=dest, purpose="expedition_dry_lane")
                    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                        raise Replan("远征步行被中断")
                st = state.refresh_status(ex.client, max_age_s=0)
                if state.world_scope() != scope or not _safe(state, st) or not _dry_stance(state, st):
                    raise Replan("远征未能确认干地安全落脚")
                if block_cell(feet_pos(st)) != hop_start:
                    break
            else:
                raise EnvBlocked("远征未找到连续干地或两岸可验证的水道", missing_predicate="expedition_route",
                                 searched_volume="沿远征方位短程路探", wake_on="chunk_moved")

            st = state.refresh_status(ex.client, max_age_s=0)
            if state.world_scope() != scope or not _safe(state, st) or not _dry_stance(state, st):
                raise Replan("远征移动后未确认安全落脚")
            after = feet_pos(st)
            shift, landed = _horizontal(pos, after), block_cell(after)
            if shift < .5 or landed in used:
                raise Replan("远征未能推进到新的落脚点")
            if not traveled:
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
                if not village and (next_hint := memo.query_unvisited_radar_direction(after)):
                    if next_hint != hint and abs(next_hint.pos[1] - after[1]) <= 16 and not memo.is_blocked(next_hint.pos):
                        target, hint, detour = next_hint.pos, next_hint, 0.0
                        card_hit("C-258", "远征分段转向新的雷达线索")
            if not village and _horizontal(after, target) <= 3:
                target, hint, detour = _compass(memo, after), None, 0.0
            elif _horizontal(after, target) >= _horizontal(pos, target) - .1 * shift:
                detour += shift
                if detour >= 24:
                    raise EnvBlocked("远征绕行未能恢复朝目标推进", missing_predicate="expedition_route",
                                     searched_volume="连续 24 格绕行", wake_on="chunk_moved")
            else:
                detour = 0.0
            pos = after
        if _horizontal(start, pos) < _LEG:
            raise Replan("远征用完短段移动预算且未有效外扩")
