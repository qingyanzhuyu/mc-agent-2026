"""Collect recipe string from observed webs or a single daytime spider."""
from __future__ import annotations

from math import dist, hypot
from time import monotonic

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, rec
from .combat_materials import SWORDS, carried_sword
from .combat_scene import Encounter, _aim, _open_retreat, gate_reason, interrupted
from .encounter import _retreat_clear, wait_attack_cooldown
from .field import (
    LocalMoveMiss, _drop_name, _grounded, _standable_cell, collect_drops, equip_item, move_local, scan_blocks,
    scan_entities,
)
from .items import AIR, PASSABLE_COVER, bare
from .nav import _hop_center
from .observations import observe_block, refresh_inventory
from .registry import register
from .sightline import block_cell, can_reach_block, eye_pos, eye_to_block_dist, feet_pos, point3, ray_clear_to_point
from .world_memo import memo_for

_WEB_RADIUS = 24
_MINE_RADIUS = 32
_SPIDER_RADIUS = 14
_WEB_REACH = 4.2
_SPIDER_REACH = 2.9
_NO_SOURCE_RETRY_S = 180
_STRONG_SWORDS = frozenset(SWORDS) - {"wooden_sword", "golden_sword"}
_STOP_ON = ("hurt", "death")
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_CLEAR = AIR | PASSABLE_COVER


def _unavailable(reason, *, retry_after_s=45):
    card_hit("C-612", f"采线暂不可用，退避 {retry_after_s} 秒：{reason}")
    return EnvBlocked(reason, missing_predicate="safe_string_source",
                      searched_volume="蜘蛛网 24 格；已知矿井 32 格；蜘蛛 14 格",
                      wake_on="cooldown", retry_after_s=retry_after_s)


def _mineshaft_leads(st, memo):
    try:
        y = block_cell(feet_pos(st))[1]
    except Replan:
        return
    for cell in memo.landmarks("mineshaft", dimension=st.get("dimension") or "overworld"):
        if abs(cell[1] - y) <= 2 and eye_to_block_dist(st, cell) <= _MINE_RADIUS:
            yield cell


def _living(row):
    health = row.get("health")
    return health is None or (type(health) in (int, float) and health > 0)


def _nearby_spider(row, origin):
    if bare(row.get("name")) != "spider" or not _living(row) or type(row.get("id")) is not int:
        return False
    try:
        pos = point3(row.get("pos"))
    except Replan:
        return False  # /status.nearest_hostile normally has no position; range alone is not a hint.
    return abs(block_cell(pos)[1] - block_cell(origin)[1]) <= 2 and dist(origin, pos) <= _SPIDER_RADIUS


def string_source_observed(state, memo, *, is_day):
    """Planner hint from existing observations; execution verifies each source."""
    st = state.snapshot()
    sword = carried_sword(state)
    if sword is None:
        return False
    if next(_mineshaft_leads(st, memo), None) is not None:
        return True
    if is_day is not True or sword not in _STRONG_SWORDS or gate_reason(state, st, min_health=16):
        return False
    try:
        origin = feet_pos(st)
    except Replan:
        return False
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=12)
    if len(rows) >= 40:
        return False
    threats = [row for row in rows if (row.get("type") == "hostile" or
               bare(row.get("name")) in ("spider", "cave_spider", "creeper")) and _living(row)
               and dist(origin, row["pos"]) <= _SPIDER_RADIUS]
    nearest = st.get("nearest_hostile") or {}
    return len(threats) == 1 and _nearby_spider(threats[0], origin) and (
        not nearest or nearest.get("dist", 0) > _SPIDER_RADIUS or nearest.get("id") == threats[0]["id"]
    )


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
    rows = ex.client.get_entities(radius=_SPIDER_RADIUS,
                                  types=["hostile", "spider", "cave_spider", "creeper"]).get("entities") or ()
    if len(rows) >= 40:
        raise _unavailable("探测达到实体上限，不能确认落单蜘蛛", retry_after_s=_NO_SOURCE_RETRY_S)
    threats = [row for row in rows if _living(row)]
    if (nearest := st.get("nearest_hostile")) and nearest.get("dist", 0) <= _SPIDER_RADIUS:
        if not any(row.get("id") == nearest.get("id") for row in threats):
            threats.append(nearest)
    return threats


def _lone_spider(ex, st, target_id=None):
    threats = _threats(ex, st)
    if len(threats) == 1:
        row = threats[0]
        if (target_id is None or row.get("id") == target_id) and _nearby_spider(row, feet_pos(st)):
            return row
    return None


def _short_approach(st, spider):
    start = feet_pos(st)
    x, y, z = spider["pos"]
    dx, dz = x - start[0], z - start[2]
    horizontal = hypot(dx, dz)
    if block_cell((x, y, z))[1] != block_cell(start)[1] or horizontal <= 2:
        return None
    scale = min(5, horizontal - 2) / horizontal
    dest = block_cell((start[0] + dx * scale, start[1], start[2] + dz * scale))
    return _hop_center(dest) if dest != block_cell(start) else None


def _can_swing(ex, st, aim):
    eye = eye_pos(st)
    return dist(eye, aim) <= _SPIDER_REACH and ray_clear_to_point(
        ex, eye, aim, passable=_CLEAR, reject_waterlogged=True,
    )


def _hunt_spider(ex, state, sword, target_count, scope, epoch):
    st = state.refresh_status(ex.client, max_age_s=0)
    _check_attempt(ex, state, scope, epoch)
    if bare(st.get("dimension")) != "overworld" or st.get("is_day") is not True or sword not in _STRONG_SWORDS:
        raise _unavailable("没有可采的蜘蛛网；猎蛛需要主世界白天和石剑或更好的剑",
                           retry_after_s=_NO_SOURCE_RETRY_S)
    if gate_reason(state, st, min_health=16) or (spider := _lone_spider(ex, st)) is None:
        raise _unavailable("没有可采的蜘蛛网，也未确认可猎取的落单蜘蛛", retry_after_s=_NO_SOURCE_RETRY_S)
    _require_footing(ex, state, st, hp=16)
    aim = _aim(spider)
    if not _can_swing(ex, st, aim):
        dest = _short_approach(st, spider)
        if dest is None or not _retreat_clear(ex, st["pos"], dest):
            raise _unavailable("无法经确认的干燥平地接近蜘蛛")
    if (retreat := _open_retreat(ex, st, aim)) is None:
        raise _unavailable("落单蜘蛛附近未确认干燥平地退路")
    target_id = spider["id"]
    scene = Encounter(st, retreat, spider, aim, 0, _SPIDER_RADIUS, 0, open_field=True)
    before = state.count("string")
    last_hit = float("-inf")
    moves_left = 3
    try:
        yield from equip_item(ex, state, sword)
        for hit in range(6):
            wait_attack_cooldown(last_hit, 0.625)
            while True:
                st = state.refresh_status(ex.client, max_age_s=0)
                _check_attempt(ex, state, scope, epoch)
                if st.get("is_day") is not True or (spider := _lone_spider(ex, st, target_id)) is None:
                    raise _unavailable("天色已变或蜘蛛不再落单，停止接战")
                _require_footing(ex, state, st, hp=16 if hit == 0 else 12)
                aim = _aim(spider)
                if _can_swing(ex, st, aim):
                    break
                dest = _short_approach(st, spider)
                if not moves_left or dest is None or not _retreat_clear(ex, st["pos"], dest):
                    raise _unavailable("无法经确认的干燥平地接近蜘蛛")
                if not _retreat_clear(ex, dest, retreat):
                    retreat = _open_retreat(ex, {**st, "pos": dest}, aim)
                    if retreat is None:
                        raise _unavailable("新站位没有干燥退路，停止接近蜘蛛")
                    scene = Encounter(st, retreat, spider, aim, 0, _SPIDER_RADIUS, 0, open_field=True)
                moves_left -= 1
                yield from move_local(ex, state, dest, rng=0, max_distance=6, retries=0, stop_on=_STOP_ON)
            if not _retreat_clear(ex, st["pos"], retreat):
                retreat = _open_retreat(ex, st, aim)
                if retreat is None:
                    raise _unavailable("未确认可用退路，停止接战")
                scene = Encounter(st, retreat, spider, aim, 0, _SPIDER_RADIUS, 0, open_field=True)
            if hit == 0:
                card_hit("C-612", "白天干地确认单只蜘蛛，开始限次挥剑取线")
            result = ex.attack(target_id, timeout_ms=750, max_hits=1, chase=False, weapon=sword, stop_on=_STOP_ON)
            last_hit = monotonic()
            yield rec("attack", result, entity=target_id)
            if result.get("interrupted_by"):
                raise Replan(f"攻击中断（interrupted_by={result['interrupted_by']}）")
            if result.get("killed"):
                break
        else:
            raise _unavailable("蜘蛛未在挥剑预算内击杀，停止接战")
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_attempt(ex, state, scope, epoch)
        _require_footing(ex, state, st)
        if any(row.get("id") != target_id for row in _threats(ex, st)):
            raise _unavailable("击杀后安全处境改变，停止拾取")
        refresh_inventory(ex, state)
        if state.count("string") < target_count:
            scan = scan_entities(ex, state, "item", radius=4)
            _check_attempt(ex, state, scope, epoch)
            st = state.snapshot()
            if not scan["ready"] or gate_reason(state, st, min_health=12):
                raise _unavailable("查看掉落物时已无法安全拾取")
            drops = [row for row in scan["entities"] if _drop_name(row) == "string" and (
                block_cell(row["pos"]) == block_cell(st["pos"]) or _retreat_clear(ex, st["pos"], row["pos"])
            )]
            yield from collect_drops(ex, state, "string", radius=4, max_targets=1, observed=drops)
    except Replan as exc:
        if state.world_scope() == scope and ex._preempt_epoch == epoch:
            yield from interrupted(ex, state, scene, exc)
        raise
    if state.count("string") < target_count:
        raise _unavailable(f"本次蜘蛛实收 {state.count('string') - before} 根丝线，尚未攒足 {target_count} 根")


@register
class GatherString(Skill):
    name = "gather_string"
    goal = "acq:string"
    description = "用剑采蜘蛛网，或白天安全猎取落单蜘蛛的丝线"
    params = {"count": Param(int, "背包丝线最终持有量", default=2, min=1, max=6)}

    @classmethod
    def blocked(cls, state):
        return gate_reason(state, state.snapshot(), min_health=12) or (
            "" if carried_sword(state) else "采线需要一把剑"
        )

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
