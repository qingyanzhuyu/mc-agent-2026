"""Collect recipe string from observed webs or a single daytime spider."""
from __future__ import annotations

from dataclasses import replace
from math import dist
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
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
from .nav import _hop_center
from .observations import observe_block, refresh_inventory
from .registry import register
from .sightline import block_cell, can_reach_block, eye_to_block_dist, feet_pos
from .world_memo import memo_for

_WEB_RADIUS = 24
_MINE_RADIUS = 32
_WEB_REACH = 4.2
_NO_SOURCE_RETRY_S = 180
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_CLEAR = AIR | PASSABLE_COVER


def _unavailable(reason, *, retry_after_s=45):
    card_hit("C-612", f"采线暂不可用，退避 {retry_after_s} 秒：{reason}")
    return EnvBlocked(reason, missing_predicate="safe_string_source",
                      searched_volume=f"蜘蛛网 24 格；已知矿井 32 格；蜘蛛 {_SPIDER_RADIUS} 格",
                      wake_on="cooldown", retry_after_s=retry_after_s)


def _mineshaft_leads(st, memo):
    try:
        y = block_cell(feet_pos(st))[1]
    except Replan:
        return
    for cell in memo.landmarks("mineshaft", dimension=st.get("dimension") or "overworld"):
        if abs(cell[1] - y) <= 2 and eye_to_block_dist(st, cell) <= _MINE_RADIUS:
            yield cell


def string_source_observed(state, memo, *, is_day):
    """Planner hint from existing observations; execution verifies each source."""
    st = state.snapshot()
    sword = carried_sword(state)
    if sword is None:
        return False
    if next(_mineshaft_leads(st, memo), None) is not None:
        return True
    if (is_day is not True or bare(st.get("dimension")) != "overworld"
            or sword not in _STRONG_SWORDS or gate_reason(state, st, min_health=12)):
        return False
    try:
        origin = feet_pos(st)
    except Replan:
        return False
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=12)
    return any(spider_candidate(row, origin) and not spider_cooling(state, row["id"])
               and day_hunt_clear(None, st, rows, row["id"]) for row in rows)


def _string_source_blocker(state, st):
    if string_source_observed(state, memo_for(state), is_day=overworld_day(st)):
        return ""
    card_hit("C-872", "缺线且未见线源，拦截采线派发")
    return "未观测到可用线源（蜘蛛网、同层矿井或白天落单蜘蛛）"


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
    for dy in (0, -1):
        for dx, dz in _CARDINAL:
            dest = _hop_center((x + dx, y + dy, z + dz))
            if _standable_cell(ex, dest) and (not reach_web or _web_reachable(ex, {**st, "pos": dest}, anchor)):
                return dest
    return None


def _known_mineshaft(ex, state, st):
    # A rail is a lead, not permission to dig or descend blindly into a mine.
    blocked = False
    for cell in sorted(_mineshaft_leads(st, memo_for(state)), key=lambda p: eye_to_block_dist(st, p)):
        if eye_to_block_dist(st, cell) <= _WEB_REACH:
            continue
        if bare(observe_block(ex, cell, force=True).get("name")) in {"rail", "cobweb"}:
            if dest := _stand_near(ex, st, cell, reach_web=False):
                return dest
            blocked = True
    if blocked:
        raise _unavailable("矿井线索已复核，但没有安全落脚点")
    return None


def _check_attempt(ex, state, scope, epoch):
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("采线期间世界已变化或技能被抢占")


def _cut_webs(ex, state, target_count, sword, scope, epoch):
    scan = scan_blocks(ex, state, "cobweb", radius=_WEB_RADIUS, verify=False)
    _check_attempt(ex, state, scope, epoch)
    if not scan["ready"]:
        raise _unavailable("区块尚未就绪，不能确认蜘蛛网", retry_after_s=_NO_SOURCE_RETRY_S)
    st = state.snapshot()
    if not scan["blocks"] and (dest := _known_mineshaft(ex, state, st)) is not None:
        _require_web_stance(ex, state, st)
        try:
            card_hit("C-612", "沿已记录矿井到确认的落脚点后复扫蜘蛛网")
            yield from move_local(ex, state, dest, rng=0, max_distance=34, retries=0, stop_on=_STOP_ON)
        except LocalMoveMiss as exc:
            raise _unavailable("矿井线索的安全站位暂不可达") from exc
        scan = scan_blocks(ex, state, "cobweb", radius=_WEB_RADIUS, verify=False)
        _check_attempt(ex, state, scope, epoch)
        if not scan["ready"]:
            raise _unavailable("进矿道后区块尚未就绪，不能确认蜘蛛网")
        st = state.snapshot()
    cells = sorted({block_cell(row["pos"]) for row in scan["blocks"] if row["name"] == "cobweb"},
                   key=lambda cell: eye_to_block_dist(st, cell))
    moves_left = 2
    inaccessible = False
    for cell in cells:
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_attempt(ex, state, scope, epoch)
        if not _web_reachable(ex, st, cell):
            if not moves_left or abs(cell[1] - st["pos"][1]) > 3 or (
                dest := _stand_near(ex, st, cell, reach_web=True)
            ) is None:
                inaccessible = True
                continue
            _require_web_stance(ex, state, st)
            moves_left -= 1
            try:
                st = yield from move_local(ex, state, dest, rng=0, max_distance=26, retries=0, stop_on=_STOP_ON)
            except LocalMoveMiss:
                inaccessible = True
                continue
        if not _web_reachable(ex, st, cell):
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
        before = state.count("string")
        card_hit("C-612", "复核近场蜘蛛网，保留主手剑砍网收线")
        result = ex.dig(list(cell), collect=True, tool="hand", stop_on=_STOP_ON, retries=0)
        yield rec("dig", result, pos=cell)
        _check_attempt(ex, state, scope, epoch)
        if result.get("interrupted_by"):
            raise Replan("砍网被中断，请重新观察")
        refresh_inventory(ex, state)
        if state.count("string") <= before:
            raise _unavailable("砍网后背包未确认丝线增加")
        if state.count("string") >= target_count:
            return
    if inaccessible:
        raise _unavailable("已观察到蜘蛛网，但没有确认的安全采集站位")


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
    description = "用剑采蜘蛛网，或白天安全猎取落单蜘蛛的丝线"
    params = {"count": Param(int, "背包丝线最终持有量", default=2, min=1, max=6)}

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if reason := gate_reason(state, st, min_health=12):
            return reason
        if not carried_sword(state):
            return "采线需要一把剑"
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
        if state.count("string") >= target_count:
            return
        if (sword := carried_sword(state)) is None:
            raise Replan("采线需要一把剑")
        card_hit("C-612", "缺线且持剑，派发近场采线探测")  # card_hit 在入口：无候选也要记录实际派发
        scope, epoch = state.world_scope(), ex._preempt_epoch
        yield from _cut_webs(ex, state, target_count, sword, scope, epoch)
        if state.count("string") < target_count:
            yield from _hunt_spider(ex, state, sword, target_count, scope, epoch)
