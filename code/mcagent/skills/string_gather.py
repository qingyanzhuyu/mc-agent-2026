"""Collect recipe string from observed webs or a safe single-spider encounter."""
from __future__ import annotations

from dataclasses import replace
from heapq import heappop, heappush
from math import dist
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .brake_remedies import place_own_station, reclaim_own_station
from .combat_materials import carried_sword
from .combat_control import check_interrupted, check_preempted
from .combat_scene import Encounter, _aim, _open_retreat, gate_reason, interrupted
from .day_hunt import (
    SPIDER_RADIUS as _SPIDER_RADIUS, STOP_ON as _STOP_ON, STRONG_SWORDS as _STRONG_SWORDS,
    SpiderApproachMiss, approach_spider, can_swing_spider, day_hunt_clear, living, overworld_day,
    short_spider_approach, spider_approach_failed, spider_approach_succeeded, spider_candidate, spider_cooling,
    spider_retry_remaining,
)
from .encounter import _retreat_clear, wait_attack_cooldown
from .field import (
    LocalMoveMiss, _drop_name, _grounded, _standable_cell, collect_drops, equip_item, move_local, scan_blocks,
    scan_entities,
)
from .items import AIR, PASSABLE_COVER, bare
from .mine_return import _local_crafting_table, is_in_known_mine
from .mine_spider import (
    ACTIVE_STOCK, PASSIVE_STOCK, _enemies, close_spider_candidate, fight_mine_spider, lone_mine_spider,
    mine_mouth, mine_weapon, underground_spider_context,
)
from .nav import _hop_center
from .night_shelter import hostile_clear
from .observations import observe_block, refresh_inventory
from .ore_ledger import _dry_edge, _walk_edge
from .recipes import RECIPES, _ingredient_items, craft_recipe, craft_table_cooling, craft_window_backoff_reason
from .registry import register
from .sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist, feet_pos
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_WEB_RADIUS = 24
_MINE_RADIUS = 32
_MINE_LEAD_Y = 16
_KNOWN_MINE_RADIUS = 24
_MINE_STAIR_STEPS = 32
_MINE_STAIR_SEARCH = 64
_WEB_REACH = 4.2
_NO_SOURCE_RETRY_S = 180
_TWO_STRING_TARGET = 2
_PROTECTED_SPIDER_SIGHTING_S = 180
_IRON_PLUS_SWORDS = frozenset(("iron_sword", "diamond_sword", "netherite_sword"))
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_CLEAR = AIR | PASSABLE_COVER
_TABLE = "crafting_table"
_PLANKS = _ingredient_items("#planks")
_SWORD_STONE = _ingredient_items(RECIPES["stone_sword"].ingredients[0][0])
_MISSING_WEB_SWORD = "采线缺剑：现场制剑需要已登记矿井、足够材料及不在退避的安全近场工作台"


def _unavailable(reason, *, retry_after_s=45):
    card_hit("C-612", f"采线暂不可用，退避 {retry_after_s} 秒：{reason}")
    return EnvBlocked(reason, missing_predicate="safe_string_source",
                      searched_volume=f"蜘蛛网 24 格；已知矿井 32 格；蜘蛛 {_SPIDER_RADIUS} 格",
                      wake_on="cooldown", retry_after_s=retry_after_s)


def _mineshaft_leads(state, st, memo):
    try:
        origin = feet_pos(st)
    except Replan:
        return
    y = block_cell(origin)[1]
    in_mine = None
    for cell in memo.landmarks("mineshaft", dimension=st.get("dimension") or "overworld"):
        dy = abs(cell[1] - y)
        if dy <= _MINE_LEAD_Y and eye_to_block_dist(st, cell) <= _MINE_RADIUS:
            yield cell
        elif _MINE_LEAD_Y < dy <= _KNOWN_MINE_RADIUS and dist(origin, _hop_center(cell)) <= _KNOWN_MINE_RADIUS:
            if in_mine is None:
                in_mine = is_in_known_mine(state, origin, require_record=True)
            if in_mine:
                yield cell


def _safe_sword_worksite(state, st):
    return (not gate_reason(state, st, min_health=12) and hostile_clear(st, 8.0)
            and not state.safety_intent and not state.get_active_escape()
            and state.get_in_wall() is None and not state.has_contact_fire(st))


def _sword_recipe(state, *, make_table):
    """Budget shared planks before starting; don't rely on mixed-wood gateway crafting."""
    missing_stick = not state.count("stick")
    if craft_window_backoff_reason(state, "stone_sword") or (
        (make_table or missing_stick) and craft_window_backoff_reason(state, _TABLE if make_table else "stick")
    ):
        return None
    planks = [state.count(name) for name in _PLANKS]

    def spend_planks(qty):
        # Spending from the largest pile is worst-case for the next same-wood recipe.
        largest = max(range(len(planks)), key=planks.__getitem__)
        if planks[largest] < qty:
            return False
        planks[largest] -= qty
        return True

    if make_table and not spend_planks(RECIPES[_TABLE].ingredients[0][1]):
        return None
    if missing_stick and not spend_planks(RECIPES["stick"].ingredients[0][1]) and state.count("bamboo") < 2:
        return None
    if sum(state.count(name) for name in _SWORD_STONE) >= RECIPES["stone_sword"].ingredients[0][1]:
        return "stone_sword"
    if max(planks) >= RECIPES["wooden_sword"].ingredients[0][1]:
        return "wooden_sword"
    return None


def _portable_sword_recipe(state):
    if not state.is_in_sealed_shelter():
        return _sword_recipe(state, make_table=not state.count(_TABLE))
    return None


def _can_prepare_web_sword(state, st, memo):
    if not _safe_sword_worksite(state, st):
        return False
    if _portable_sword_recipe(state):
        return True
    dim = state.world_scope()[0]
    return bool(_sword_recipe(state, make_table=False) and any(
        eye_to_block_dist(st, pos) <= STATION_EYE_REACH
        and not memo.is_blocked(pos, dimension=dim, category="station")
        for pos in memo.stations(_TABLE, dimension=dim)
    ))


def mine_web_survey_needed(state, memo):
    return (state.count("string") < ACTIVE_STOCK and bool(carried_sword(state))
            and underground_spider_context(state, state.st)
            and next(_mineshaft_leads(state, state.st, memo), None) is None)


def string_source_observed(state, memo, *, is_day):
    """Planner hint from existing observations; execution verifies each source."""
    st = state.snapshot()
    sword = carried_sword(state)
    if sword:
        other_level = False
        for lead in _mineshaft_leads(state, st, memo):
            if abs(lead[1] - block_cell(st["pos"])[1]) <= 2:
                return True
            other_level = True
        if other_level:
            card_hit("C-977", "采线门禁接受已登记的上下邻层矿井")
            return True
    elif next(_mineshaft_leads(state, st, memo), None) is not None and _can_prepare_web_sword(state, st, memo):
        card_hit("C-977", "已登记矿井且安全近场可制剑，开放缺剑采线")
        return True
    held = state.count("string")
    if held >= ACTIVE_STOCK or gate_reason(state, st, min_health=12):
        return False
    try:
        origin = feet_pos(st)
    except Replan:
        return False
    scope = state.world_scope()
    protected = (held < _TWO_STRING_TARGET and (sword in _IRON_PLUS_SWORDS or state.count("shield"))
                 and not state.safety_intent and not state.get_active_escape()
                 and state.get_in_wall() is None and not state.has_contact_fire(st))
    mine = underground_spider_context(state, st)
    if mine:
        if not mine_weapon(state):
            return False
        max_age_s = 12
    elif is_day is True and bare(st.get("dimension")) == "overworld" and sword in _STRONG_SWORDS:
        max_age_s = 60
    else:
        return False

    rows = memo.recent_objective_entities(scope, max_age_s=max_age_s)
    extended_sighting = protected and not rows
    if extended_sighting:
        rows = memo.recent_objective_entities(scope, max_age_s=_PROTECTED_SPIDER_SIGHTING_S)

    if mine:
        spider = lone_mine_spider(state, st, rows, origin=origin)
    else:
        spider = next((row for row in rows if spider_candidate(row, origin)
                       and not spider_cooling(state, row["id"]) and day_hunt_clear(None, st, rows, row["id"])), None)
    if spider is not None:
        if extended_sighting:
            card_hit("C-1208", "有盾或铁级剑，采用 180 秒内通过原安全门禁的蜘蛛线索凑两根线")
        if not mine and not memo.recent_objective_entities(scope, max_age_s=12):
            card_hit("C-977", "白天采线门禁接受超过 12 秒的蜘蛛观测")
        return True
    if protected and held == 1 and sword and hostile_clear(st, _SPIDER_RADIUS) and not state.is_in_sealed_shelter():
        card_hit("C-1208", "已有一根线且近场无敌，放行有退避的采网探测补齐两根")
        return True
    return False


def _string_source_blocker(state, st):
    if string_source_observed(state, memo_for(state), is_day=overworld_day(st)):
        return ""
    card_hit("C-872", "缺线且未见线源，拦截采线派发")
    return "未观测到可用线源（蜘蛛网、邻近矿井或可猎取的落单蜘蛛）"


def _require_footing(ex, state, st, *, hp=12):
    if reason := gate_reason(state, st, min_health=hp):
        raise _unavailable(reason)
    if not _grounded(ex, st, force=True):
        raise _unavailable("采线前未确认干燥地面承重")


def _require_web_stance(ex, state, st):
    if (enemy := st.get("nearest_hostile")) and enemy.get("dist", 0) < 8:
        raise _unavailable("敌怪已近身，暂不采网")
    _require_footing(ex, state, st)


def _web_reachable(ex, st, cell):
    # Stay below §4.2's auto-approach threshold; verify eye distance and line of sight.
    return can_reach_block(ex, st, cell, reach=_WEB_REACH, passable=_CLEAR, reject_waterlogged=True)


def _stand_near(ex, st, anchor, *, reach_web):
    x, y, z = anchor
    for dy in ((0, -1, -2) if reach_web else (0, -1)):
        for dx, dz in _CARDINAL:
            dest = _hop_center((x + dx, y + dy, z + dz))
            if _standable_cell(ex, dest) and (not reach_web or _web_reachable(ex, {**st, "pos": dest}, anchor)):
                if dy == -2:
                    card_hit("C-1060", "顶层蜘蛛网下两格找到安全且可砍网的站位")
                return dest
    return None


def _known_mineshaft(ex, state, st, *, stairs_only):
    # A rail is a lead, not permission to dig or descend blindly into a mine.
    blocked = False
    leads = tuple(_mineshaft_leads(state, st, memo_for(state)))
    if not leads:
        return None
    stance = block_cell(st["pos"])
    vc = voxel_cache_for(state)
    dimension = state.world_scope()[0]
    for cell in sorted(leads, key=lambda p: (abs(p[1] - stance[1]) > 2, eye_to_block_dist(st, p))):
        stairs = abs(cell[1] - stance[1]) > 2
        if (stairs_only and not stairs) or eye_to_block_dist(st, cell) <= _WEB_REACH:
            continue
        if vc.is_unreachable("gather_string", cell, dimension=dimension, stance_cell=stance):
            continue
        name = bare(observe_block(ex, cell, force=True).get("name"))
        if name in {"rail", "cobweb"}:
            if dest := _stand_near(ex, st, cell, reach_web=stairs and name == "cobweb"):
                return dest, stairs
            blocked = True
    if blocked and not stairs_only:  # Visible webs are handled by the per-web loop.
        raise _unavailable("矿井线索已复核，但没有安全落脚点")
    return None


def _check_attempt(ex, state, scope, epoch):
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("采线期间世界已变化或技能被抢占")


def _mine_stair_route(ex, origin, dest):
    """Search only short, supported walking edges; never excavate toward a hint."""
    start, goal = block_cell(origin), block_cell(dest)

    def estimate(cell):
        return max(abs(cell[1] - goal[1]), abs(cell[0] - goal[0]) + abs(cell[2] - goal[2]))

    distance = estimate(start)
    pending = [(distance, distance, start)]
    parents = {}
    depth = {start: 0}
    evidence = {}
    for _ in range(_MINE_STAIR_SEARCH):
        if not pending:
            break
        cost, remaining, here = heappop(pending)
        steps = cost - remaining
        if steps != depth[here]:
            continue
        if here == goal:
            route = []
            while here != start:
                route.append(_hop_center(here))
                here = parents[here]
            return route[::-1]
        src = origin if here == start else _hop_center(here)
        x, y, z = here
        dy = (goal[1] > y) - (goal[1] < y)
        for dx, dz in _CARDINAL:
            for rise in ((dy, 0) if dy else (0,)):
                nxt = x + dx, y + rise, z + dz
                remaining = estimate(nxt)
                if steps + 1 + remaining > _MINE_STAIR_STEPS or steps + 1 >= depth.get(nxt, _MINE_STAIR_STEPS + 1):
                    continue
                if _dry_edge(ex, src, _hop_center(nxt), evidence, single_step=True) is not None:
                    parents[nxt], depth[nxt] = here, steps + 1
                    heappush(pending, (steps + 1 + remaining, remaining, nxt))
    return None


def _follow_mine_stairs(ex, state, st, dest, scope, epoch):
    src = feet_pos(st)
    route = _mine_stair_route(ex, src, dest)
    if not route:
        return "邻层矿井未确认有连续干燥台阶"
    used_stairs = False
    for point in route:
        _check_attempt(ex, state, scope, epoch)
        _require_web_stance(ex, state, state.refresh_status(ex.client, max_age_s=0))
        landed = yield from _walk_edge(ex, state, src, point, dim=scope[0], scope=scope, epoch=epoch,
                                       single_step=True, reason="string_mineshaft_stair")
        if landed is None:
            return "邻层矿井台阶已变化或未抵达确认站位"
        if not used_stairs and point[1] != src[1]:
            used_stairs = True
            card_hit("C-977", "沿复核的干燥台阶走向已登记的邻层矿井")
        src = point


def _cut_webs(ex, state, target_count, sword, scope, epoch):
    scan = scan_blocks(ex, state, "cobweb", radius=_WEB_RADIUS, verify=False)
    _check_attempt(ex, state, scope, epoch)
    if not scan["ready"]:
        raise _unavailable("区块尚未就绪，不能确认蜘蛛网", retry_after_s=_NO_SOURCE_RETRY_S)
    st = state.snapshot()
    local_web = any(abs(row["pos"][1] - st["pos"][1]) <= 3 for row in scan["blocks"])
    approach = None if local_web else _known_mineshaft(ex, state, st, stairs_only=bool(scan["blocks"]))
    if approach is not None:
        dest, stairs = approach
        _require_web_stance(ex, state, st)
        if stairs:
            miss = yield from _follow_mine_stairs(ex, state, st, dest, scope, epoch)
            if miss and not scan["blocks"]:
                raise _unavailable(miss)
        else:
            try:
                card_hit("C-612", "沿已记录矿井到确认的落脚点后复扫蜘蛛网")
                yield from move_local(ex, state, dest, rng=0, max_distance=34, retries=0, stop_on=_STOP_ON)
            except LocalMoveMiss as exc:
                raise _unavailable("矿井线索的安全站位暂不可达") from exc
            miss = None
        if miss is None:
            scan = scan_blocks(ex, state, "cobweb", radius=_WEB_RADIUS, verify=False)
            _check_attempt(ex, state, scope, epoch)
            if not scan["ready"]:
                raise _unavailable("进矿道后区块尚未就绪，不能确认蜘蛛网")
        st = state.snapshot()
    cells = sorted({block_cell(row["pos"]) for row in scan["blocks"] if row["name"] == "cobweb"},
                   key=lambda cell: eye_to_block_dist(st, cell))
    vc = voxel_cache_for(state)
    dimension = scope[0]
    moves_left = 2
    inaccessible = False
    for cell in cells:
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_attempt(ex, state, scope, epoch)
        stance = block_cell(st["pos"])
        if vc.is_unreachable("gather_string", cell, dimension=dimension, stance_cell=stance):
            card_hit("C-806", "同站位跳过冷却中的蜘蛛网")
            inaccessible = True
            continue
        reachable = _web_reachable(ex, st, cell)
        if not reachable:
            within_height = abs(cell[1] - st["pos"][1]) <= 3
            if within_height and not moves_left:
                inaccessible = True
                continue  # A spent move budget does not establish unreachability.
            if within_height and (dest := _stand_near(ex, st, cell, reach_web=True)) is not None:
                _require_web_stance(ex, state, st)
                moves_left -= 1
                try:
                    landed = yield from move_local(ex, state, dest, rng=0, max_distance=26, retries=0, stop_on=_STOP_ON)
                except LocalMoveMiss:
                    landed = None  # Cool the stance from which the route failed.
                _check_attempt(ex, state, scope, epoch)
                if landed is not None:
                    st = landed
                    stance = block_cell(st["pos"])
                    reachable = _web_reachable(ex, st, cell)
            if not reachable:
                vc.mark_unreachable("gather_string", cell, dimension=dimension, stance_cell=stance)
                card_hit("C-806", "无安全采集站位的蜘蛛网进入冷却")
                inaccessible = True
                continue
        _require_web_stance(ex, state, st)
        _check_attempt(ex, state, scope, epoch)
        yield from equip_item(ex, state, sword)
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_attempt(ex, state, scope, epoch)
        _require_web_stance(ex, state, st)
        if not _web_reachable(ex, st, cell):
            raise _unavailable("砍网前站位已变化")
        web = observe_block(ex, cell, force=True)
        if bare(web.get("name")) != "cobweb":
            continue
        if web.get("diggable") is False:
            inaccessible = True
            continue
        # Java shears drop the cobweb itself, not recipe string.
        before = state.count("string")
        card_hit("C-612", "复核近场蜘蛛网，保留主手剑砍网收线")
        card_hit("C-999", "剑采蜘蛛网收线")
        result = ex.dig(list(cell), collect=True, tool="hand", stop_on=_STOP_ON, retries=0)
        yield rec("dig", result, pos=cell)
        _check_attempt(ex, state, scope, epoch)
        if result.get("interrupted_by"):
            raise Replan("砍网被中断，请重新观察")
        refresh_inventory(ex, state)
        if state.count("string") <= before:
            raise _unavailable("砍网后背包未确认丝线增加")
        if state.count("string") >= target_count:
            return False
    return inaccessible


def _threats(ex, st):
    # §3.5: the hostile category need not include a neutral spider.
    daylight = overworld_day(st)
    radius = _SPIDER_RADIUS if daylight else 14
    result = ex.client.get_entities(radius=radius, types=["hostile", "spider", "cave_spider", "creeper"])
    rows = result.get("entities")
    if result.get("ready") is False or not isinstance(rows, list):
        raise _unavailable("蜘蛛附近实体尚未就绪")
    if len(rows) >= 40:
        raise _unavailable("探测达到实体上限，不能确认落单蜘蛛", retry_after_s=_NO_SOURCE_RETRY_S)
    threats = [row for row in rows if living(row)]
    if not daylight and (nearest := st.get("nearest_hostile")) and nearest.get("dist", 0) <= radius:
        if not any(row.get("id") == nearest.get("id") for row in threats):
            threats.append(nearest)
    return threats


def _lone_spider(ex, st, target_id=None, *, state=None, excluded=()):
    rows = _threats(ex, st)
    daylight = overworld_day(st)
    if not daylight and len(rows) != 1:
        return None
    origin = feet_pos(st)
    for row in sorted((row for row in rows if spider_candidate(row, origin)), key=lambda row: dist(origin, row["pos"])):
        eid = row["id"]
        if ((target_id is not None and eid != target_id) or eid in excluded
                or (state is not None and spider_cooling(state, eid))):
            continue
        if daylight and not day_hunt_clear(ex, st, rows, eid, rescan=lambda: _threats(ex, st)):
            continue
        if target_id is None and daylight and (len(rows) > 1 or dist(origin, row["pos"]) > 14):
            card_hit("C-791", "白天按 8 格苦力怕口径确认可猎蜘蛛")
        return row
    return None


def fight_day_spider(ex, state, scene, sword):
    """Bounded, stationary swings shared by both daylight callers; retest eyes and retreat every hit."""
    scope, epoch = state.world_scope(), ex._preempt_epoch
    target_id = scene.target["id"]
    last_hit = float("-inf")
    try:
        if not can_swing_spider(ex, scene.origin, scene.aim) and short_spider_approach(
            ex, scene.origin, scene.target
        ) is None:
            spider_approach_failed(state, target_id)
            raise SpiderApproachMiss("未确认到蜘蛛的干燥台阶路线")
        check_preempted(ex, state, epoch)
        yield from equip_item(ex, state, sword)
        for hit in range(6):
            wait_attack_cooldown(last_hit, 0.625)
            st = state.refresh_status(ex.client, max_age_s=0)
            _check_attempt(ex, state, scope, epoch)
            _require_footing(ex, state, st, hp=12 if hit == 0 else 8)
            spider = _lone_spider(ex, st, target_id, state=state) if overworld_day(st) else None
            if spider is None:
                raise _unavailable("天色已变或蜘蛛不再落单，停止接战")
            aim = _aim(spider)
            if not can_swing_spider(ex, st, aim):
                # The server walks to the last observed position, not an unbounded moving target.
                dest = short_spider_approach(ex, st, spider)
                check_preempted(ex, state, epoch)
                st = yield from approach_spider(ex, state, st, spider, dest)
                _check_attempt(ex, state, scope, epoch)
                _require_footing(ex, state, st, hp=12 if hit == 0 else 8)
                spider = _lone_spider(ex, st, target_id, state=state) if overworld_day(st) else None
                if spider is None:
                    raise _unavailable("接近后蜘蛛不再落单或超出高差，停止接战")
                aim = _aim(spider)
                if not can_swing_spider(ex, st, aim):
                    spider_approach_failed(state, target_id)
                    raise SpiderApproachMiss("寻路后未确认挥剑眼距和视线")
                spider_approach_succeeded(state, target_id)
            retreat = scene.retreat
            if not _retreat_clear(ex, st["pos"], retreat):
                retreat = _open_retreat(ex, st, aim)
                if retreat is None:
                    raise _unavailable("未确认可用退路，停止接战")
            scene = replace(scene, origin=st, retreat=retreat, target=spider, aim=aim)
            check_preempted(ex, state, epoch)
            if hit == 0:
                card_hit("C-612", "白天干地确认单只蜘蛛，开始限次挥剑取线")
            try:
                result = ex.attack(target_id, timeout_ms=750, max_hits=1, chase=False, weapon=sword, stop_on=_STOP_ON)
            except (ApiError, Replan) as exc:
                code, extra = failure(exc)
                if code != "interrupted" or extra.get("cause") != "hurt":
                    raise
                result = {"interrupted_by": "hurt"}
            last_hit = monotonic()
            yield rec("attack", result, entity=target_id)
            _check_attempt(ex, state, scope, epoch)
            if result.get("interrupted_by") != "hurt":
                check_interrupted(result)
            if result.get("killed"):
                return scene, result
        raise _unavailable("蜘蛛未在挥剑预算内击杀，停止接战")
    except (ApiError, Replan) as exc:
        if isinstance(exc, SpiderApproachMiss) and last_hit == float("-inf"):
            raise  # Still pre-contact: allow a different candidate instead of retreating from nothing.
        if (state.world_scope() == scope and ex._preempt_epoch == epoch
                and (state.safety_intent or {}).get("severity") != "urgent"):
            yield from interrupted(ex, state, scene, exc)
        if isinstance(exc, SpiderApproachMiss):
            raise _unavailable("交战后失去安全接近路线，停止追击") from exc
        raise


def _hunt_spider(ex, state, sword, target_count, scope, epoch):
    excluded = set()
    before = state.count("string")
    while len(excluded) < 3:
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_attempt(ex, state, scope, epoch)
        if not overworld_day(st) or sword not in _STRONG_SWORDS:
            raise _unavailable("没有可采的蜘蛛网；猎蛛需要主世界白天和石剑或更好的剑",
                               retry_after_s=_NO_SOURCE_RETRY_S)
        if gate_reason(state, st, min_health=12):
            raise _unavailable("没有可采的蜘蛛网，或还未恢复猎蛛所需的 12 点生命")
        spider = _lone_spider(ex, st, state=state, excluded=excluded)
        if spider is None:
            break
        _require_footing(ex, state, st)
        target_id = spider["id"]
        aim = _aim(spider)
        if (retreat := _open_retreat(ex, st, aim)) is None:
            raise _unavailable("落单蜘蛛附近未确认干燥平地退路")
        scene = Encounter(st, retreat, spider, aim, 0, _SPIDER_RADIUS, 0, open_field=True)
        try:
            scene, _ = yield from fight_day_spider(ex, state, scene, sword)
        except SpiderApproachMiss:
            pass
        else:
            try:
                yield from collect_day_spider_drops(ex, state, target_id, target_count)
            except (ApiError, Replan) as exc:
                if state.world_scope() == scope and ex._preempt_epoch == epoch:
                    yield from interrupted(ex, state, scene, exc)
                raise
        if state.count("string") >= target_count:
            return
        excluded.add(target_id)
    if excluded:
        raise _unavailable(f"本次蜘蛛实收 {state.count('string') - before} 根丝线，尚未攒足 {target_count} 根")
    raise _unavailable("没有可采的蜘蛛网，也未确认可猎取的落单蜘蛛",
                       retry_after_s=spider_retry_remaining(state) or _NO_SOURCE_RETRY_S)


def _hunt_mine_spider(ex, state, st, target_count, scope, epoch):
    try:
        if gate_reason(state, st, min_health=12) or not (weapon := mine_weapon(state)):
            raise Replan("地下猎蛛需要干地、12 点生命和剑、斧或镐")
        spider = lone_mine_spider(state, st, _enemies(ex.client))
        _check_attempt(ex, state, scope, epoch)
        if spider is None or (mouth := mine_mouth(ex, state, st, spider)) is None:
            raise Replan("未确认落单蜘蛛及安全的 1×2 矿道口")
        card_hit("C-999", "地下任何时间放行猎蛛")
        yield from fight_mine_spider(ex, state, st, spider, weapon, mouth=mouth)
    except Replan as exc:
        if type(exc) is not Replan:
            raise
        _check_attempt(ex, state, scope, epoch)
        raise _unavailable(str(exc)) from exc
    if state.count("string") < target_count:
        raise _unavailable("矿道蜘蛛已击杀，但背包丝线未攒足目标数量")


def _prepare_web_sword(ex, state, scope, epoch):
    def check_worksite():
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_attempt(ex, state, scope, epoch)
        if not _safe_sword_worksite(state, st):
            raise _unavailable("制剑站位已不安全")
        _require_footing(ex, state, st)
        return st

    st = check_worksite()
    if next(_mineshaft_leads(state, st, memo_for(state)), None) is None:
        raise _unavailable(_MISSING_WEB_SWORD)
    recipe = _sword_recipe(state, make_table=False)
    if recipe is None:
        raise _unavailable(_MISSING_WEB_SWORD)
    table, _ = yield from _local_crafting_table(ex, state, can_supply=False, allow_walk=False)
    temporary = None
    try:
        if table is None:
            if (recipe := _portable_sword_recipe(state)) is None:
                raise _unavailable(_MISSING_WEB_SWORD)
            check_worksite()
            temporary = table = yield from place_own_station(
                ex, state, _TABLE, available=lambda pos: not craft_table_cooling(state, pos),
            )
            if table is None:
                raise _unavailable("采线缺剑：未确认安全放台位")
        if not state.count("stick"):
            yield from craft_recipe(
                ex, state, "stick", empty_retries=0, allow_slot_clear=False, check_request=check_worksite,
            )
        yield from craft_recipe(
            ex, state, recipe, table_pos=table, empty_retries=0, allow_slot_clear=False,
            guard_nonstackable_output=state.is_in_sealed_shelter(), check_request=check_worksite,
        )
    except GeneratorExit:
        temporary = None  # Never issue recovery actions when the skill is aborted.
        raise
    finally:
        if temporary is not None and state.world_scope() == scope and ex._preempt_epoch == epoch:
            yield from reclaim_own_station(ex, state, _TABLE, temporary)
    _check_attempt(ex, state, scope, epoch)
    refresh_inventory(ex, state)
    if (sword := carried_sword(state)) is None:
        raise _unavailable("制剑后背包未确认有剑，停止采网")
    card_hit("C-977", f"矿井采线前确认现场合成的 {sword} 入包")
    return sword


def collect_day_spider_drops(ex, state, target_id, target_count):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    st = state.refresh_status(ex.client, max_age_s=0)
    _check_attempt(ex, state, scope, epoch)
    _require_footing(ex, state, st, hp=8)
    if not overworld_day(st) or not day_hunt_clear(
        ex, st, _threats(ex, st), target_id, rescan=lambda: _threats(ex, st)
    ):
        raise _unavailable("击杀后安全处境改变，停止拾取")
    refresh_inventory(ex, state)
    if state.count("string") >= target_count:
        return 0
    scan = scan_entities(ex, state, "item", radius=4)
    _check_attempt(ex, state, scope, epoch)
    st = state.snapshot()
    if not scan["ready"] or gate_reason(state, st, min_health=8):
        raise _unavailable("查看掉落物时已无法安全拾取")
    drops = [row for row in scan["entities"] if _drop_name(row) == "string" and (
        block_cell(row["pos"]) == block_cell(st["pos"])
        or _retreat_clear(ex, st["pos"], row["pos"])
        or short_spider_approach(ex, st, row, min_distance=0) is not None
    )]
    return (yield from collect_drops(ex, state, "string", radius=4, max_targets=1, observed=drops))


@register
class GatherString(Skill):
    name = "gather_string"
    goal = "acq:string"
    description = "用剑采蜘蛛网，或在矿道口及白天地表猎取落单蜘蛛的丝线"
    params = {
        "count": Param(int, "背包丝线最终持有量", default=2, min=1, max=6),
        "defend": Param(bool, "矿道近身防守", default=False, internal=True),
    }

    @classmethod
    def blocked(cls, state):
        if state.count("string") >= PASSIVE_STOCK:
            return "丝线库存已足，不再主动找线"
        st = state.snapshot()
        if reason := gate_reason(state, st, min_health=12):
            return reason
        if carried_sword(state) is None:
            return "" if string_source_observed(state, memo_for(state), is_day=overworld_day(st)) else _MISSING_WEB_SWORD
        return _string_source_blocker(state, st) if state.count("string") < 2 else ""

    def can_start(self, state):
        if not super().can_start(state):
            return False
        # The menu gate already checked sources below the default stock.
        held = state.count("string")
        return not (2 <= held < self.args["count"] and _string_source_blocker(state, state.snapshot()))

    def run(self, ex, state):
        refresh_inventory(ex, state)
        target_count = self.args["count"]
        st = state.refresh_status(ex.client, max_age_s=0)
        if self.args["defend"]:
            if spider := close_spider_candidate(ex.client, state, st):
                if (yield from fight_mine_spider(ex, state, st, spider, mine_weapon(state, close=True))):
                    return
            raise Replan("未确认可原地防守的落单蜘蛛，交还安全调度")
        if state.count("string") >= target_count:
            return
        scope, epoch = state.world_scope(), ex._preempt_epoch
        if (sword := carried_sword(state)) is None:
            memo = memo_for(state)
            can_craft = (next(_mineshaft_leads(state, st, memo), None) is not None
                         and _can_prepare_web_sword(state, st, memo))
            if can_craft or not (state.count("string") < ACTIVE_STOCK and mine_weapon(state)
                                 and underground_spider_context(state, st, ex.client)):
                sword = yield from _prepare_web_sword(ex, state, scope, epoch)
        inaccessible = False
        if sword:
            card_hit("C-612", "缺线且持剑，派发近场采线探测")  # card_hit 在入口：无候选也要记录实际派发
            inaccessible = yield from _cut_webs(ex, state, target_count, sword, scope, epoch)
            if state.count("string") >= target_count:
                return
            st = state.refresh_status(ex.client, max_age_s=0)
        if state.count("string") >= ACTIVE_STOCK:
            raise _unavailable("已有三根丝线，不再主动猎蛛")
        hunt_count = min(target_count, ACTIVE_STOCK)
        before = state.count("string")
        try:
            if sword is None or underground_spider_context(state, st, ex.client):
                yield from _hunt_mine_spider(ex, state, st, hunt_count, scope, epoch)
            else:
                if inaccessible:
                    card_hit("C-806", "蜘蛛网不可采且丝线不足，转入白天猎蛛兜底")
                yield from _hunt_spider(ex, state, sword, hunt_count, scope, epoch)
        except EnvBlocked as exc:
            if inaccessible and state.count("string") <= before and exc.retry_after_s != _NO_SOURCE_RETRY_S:
                _check_attempt(ex, state, scope, epoch)
                card_hit("C-806", "蛛网不可采且猎蛛未获线，按无来源挂起")
                raise _unavailable(str(exc), retry_after_s=_NO_SOURCE_RETRY_S) from exc
            raise
        if state.count("string") < target_count:
            raise _unavailable("已有三根丝线，不再主动猎蛛")
