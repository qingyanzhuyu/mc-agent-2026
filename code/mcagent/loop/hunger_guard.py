"""残血无粮与重生无粮的前置守卫：先封口/先补粮，再谈外出作业。

依据：104 次死亡里 83 次死时饱食 7~17（原版要 ≥18 才自然回血），56 次死前
出现「食物底仓不足(有效=0)」；bot 带着 1~3 颗心继续采木、装岩浆、宽域找粮。
本模块只读判定 + 派发，真正挖掘/放置仍走 NightShelter / GatherFood / 现有技能。
"""
from __future__ import annotations

from collections.abc import Mapping
from math import dist
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan, State
from ..skills.camp_access import withdraw_targets
from ..skills.night_shelter import (
    NightShelter, hostile_clear, is_night_shelter_window, night_respawn_eligible, recent_hungry_pit_exit,
    safe_for_night_work, shelter_at_stance,
)
from ..skills.recipes import EDIBLE_FOODS, EMERGENCY_HEAL_FOODS, LAST_RESORT_FOODS
from ..skills.camp_plan import COOKED_FOOD_ORDER
from ..skills.items import STONE_OR_BETTER_PICKS, bare, best_pickaxe
from ..skills.sightline import block_center
from ..skills.surface_return import is_underground
from ..skills.survival_farm import _has_farm_tools
from ..skills.survival_fish import cached_cast_water_seen
from ..skills.survival_food import (
    FOOD_RESERVE_LOW_WATER, TWO_DAY_FOOD_RESTORE, GatherFood, food_hunt_stance_ready, has_cookable_food,
    ready_food_restore,
)
from ..skills.voxel_cache import voxel_cache_for
from ..skills.world_memo import memo_for
from .night_prep import (
    FOOD_RECHECK_S, FOOD_RECHECK_WAKE, choose_food_scout, choose_food_survey,
)
from .opening_window import OPENING_LOGS

_EDIBLE_CARRIED = (*EDIBLE_FOODS, *EMERGENCY_HEAL_FOODS, *LAST_RESORT_FOODS)
DESPERATE_HP = 6.0
DESPERATE_FOOD = 18.0
SAFE_FOOD_CLEARANCE = 16.0
RESPAWN_FOOD_WINDOW_S = 180.0
_CAMP_WATER_RADIUS = 16.0
_FIELD_CELLS = 9
_FIELD_ATTEMPT_GAP_S = 6.0
_COVER_MISS_LIMIT = 2
_CAMP_FIELD: WeakKeyDictionary[State, dict] = WeakKeyDictionary()
_COVER_MISSES: WeakKeyDictionary[State, dict] = WeakKeyDictionary()


def carried_food(state) -> bool:
    return any(state.count(item) for item in _EDIBLE_CARRIED)


def desperate_no_food(state, st: Mapping | None = None) -> bool:
    """血 ≤6 且背包无可吃食物、饱食不足 18：不能再出门挖矿、采木或探索。"""
    st = state.snapshot() if st is None else st
    return (float(st.get("health", 20)) <= DESPERATE_HP
            and float(st.get("food", 20)) < DESPERATE_FOOD
            and not carried_food(state))


def respawn_without_food(state, st: Mapping | None = None) -> bool:
    """死后重生且背包无食物；只在死亡后一小段时间内争抢补给，之后交回常规调度。"""
    if state.death_epoch <= 0 or not state.deaths:
        return False
    if monotonic() - state.deaths[-1] > RESPAWN_FOOD_WINDOW_S:
        return False
    st = state.snapshot() if st is None else st
    return st.get("ready") is not False and st.get("alive") is not False and not carried_food(state)


def _camp_anchor(state):
    camp = memo_for(state).get_camp(dimension="overworld")
    if not isinstance(camp, Mapping) or not camp.get("pos"):
        return None
    try:
        return block_center(camp["pos"])
    except Replan:
        return None


def _camp_food_stock(state) -> bool:
    camp = memo_for(state).get_camp(dimension="overworld")
    stored = camp.get("stored_items") if isinstance(camp, Mapping) else None
    if not isinstance(stored, Mapping):
        return False
    counts: dict[str, int] = {}
    for raw, count in stored.items():
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            counts[bare(raw)] = counts.get(bare(raw), 0) + count
    return any(counts.get(food, 0) > 0 for food in COOKED_FOOD_ORDER)


def _camp_water_seen(state, camp) -> bool:
    memo = memo_for(state)
    if any(dist(camp, entry.pos) <= _CAMP_WATER_RADIUS
           for entry in memo.query("water", dimension="overworld")):
        return True
    return any(dist(camp, pos) <= _CAMP_WATER_RADIUS for pos in voxel_cache_for(state).observed_positions(
        ("water",), dimension="overworld", origin=camp, radius=_CAMP_WATER_RADIUS, after=0,
    ))


def _field_ledger(state) -> dict:
    record = _CAMP_FIELD.get(state)
    scope = state.world_scope()
    if record is None or record.get("scope") != scope:
        record = {"scope": scope, "camp": None, "sowed": 0, "attempt_at": float("-inf"), "done": False}
        _CAMP_FIELD[state] = record
    return record


def camp_field_ready(state, st: Mapping) -> bool:
    """种子富余、营地 16 格内有水，且这块小田还没播满九格。"""
    if st.get("is_day") is not True or is_night_shelter_window(st):
        return False
    if state.world_scope()[0] != "overworld" or is_underground(state) or state.is_in_sealed_shelter():
        return False
    record = _field_ledger(state)
    if record["done"]:
        return False
    seeds = state.count("wheat_seeds")
    if record["sowed"] == 0 and seeds < 8:
        return False
    if record["sowed"] and (seeds < 1 or record["sowed"] >= _FIELD_CELLS):
        return False
    camp = _camp_anchor(state)
    if camp is None or dist(camp, st.get("pos") or state.pos) > 12.0:
        return False  # 小田只在营地外缘：人不在营地就先干别的。
    if not _camp_water_seen(state, camp):
        return False
    return _has_farm_tools(state)


def choose_camp_field(rules, state: State, st: Mapping):
    """种地兜底：营地水源旁开 3×3 小田；播满后只交给现有农场收割逻辑。"""
    from .policy import PlanDecision

    if not camp_field_ready(state, st):
        return None
    record = _field_ledger(state)
    now = monotonic()
    if now - record["attempt_at"] < _FIELD_ATTEMPT_GAP_S:
        return None
    skill = rules._try_make("plant_seed", {"camp_field": True}, state)
    if skill is None:
        return None
    record["attempt_at"] = now
    record["sowed"] += 1
    if record["sowed"] >= _FIELD_CELLS:
        record["done"] = True
    card_hit("C-1515", f"营地小田播种第 {record['sowed']}/{_FIELD_CELLS} 格")
    return PlanDecision(skill, "rule", f"种子富余，营地水源旁开小田播种 ({record['sowed']}/{_FIELD_CELLS})",
                        objective_deferred=True)


def choose_carried_food(rules, state: State, st: Mapping):
    """把背包里的东西先变成吃的（面包/干海带/钓竿/小田），替代盲目外迁找粮。"""
    from .policy import PlanDecision, _is_urgent_escape_hazard

    if (state.inventory_dirty or state.in_safe_mode or state.active_escape_intent
            or st.get("is_sleeping") or state.get_in_wall() is not None or state.is_in_sealed_shelter()
            or state.world_scope()[0] != "overworld" or is_underground(state)
            or st.get("is_day") is not True or is_night_shelter_window(st)
            or not food_hunt_stance_ready(st) or _is_urgent_escape_hazard(state)
            or not hostile_clear(st, 12.0) or not safe_for_night_work(state, st, clear_dist=12, min_hp=0)):
        return None
    hp, food = float(st.get("health", 20)), float(st.get("food", 20))
    if hp >= 18.0 and food >= 18.0:
        return None  # 不饿也不残血，不必占用外出时间做食物。
    if ready_food_restore(state) >= FOOD_RESERVE_LOW_WATER:
        return None
    if state.count("wheat") >= 3 or state.count("hay_block") >= 1:
        skill = rules._try_make("gather_food", {
            "convert_only": True, "target_restore": FOOD_RESERVE_LOW_WATER, "cook": True, "hunt": False,
        }, state)
        if skill is not None:
            card_hit("C-1515", "随身小麦/干草先合面包再谈外出找粮")
            return PlanDecision(skill, "rule", "随身小麦先合面包，不为回血盲搜", objective_deferred=True)
    if state.count("kelp") >= 1 and has_cookable_food(state):
        skill = rules._try_make("gather_food", {
            "convert_only": True, "target_restore": FOOD_RESERVE_LOW_WATER, "cook": True, "hunt": False,
        }, state)
        if skill is not None:
            card_hit("C-1515", "随身海带先进熔炉烤干海带")
            return PlanDecision(skill, "rule", "随身海带先烤干海带，不为回血盲搜", objective_deferred=True)
    if (not state.count("fishing_rod") and state.count("string") >= 2 and state.count("stick") >= 3
            and cached_cast_water_seen(state, st)):
        skill = rules._try_make("catch_fish", {}, state)
        if skill is not None:
            card_hit("C-1515", "有线和木棍且实见安全水边，先合钓竿钓鱼")
            return PlanDecision(skill, "rule", "就近水边合竿钓鱼补粮", objective_deferred=True)
    return choose_camp_field(rules, state, st)


def _cover_skill(rules, state, st: Mapping):
    """白天用不计黑夜的封口变体；夜间沿用现有会等到天亮的避险流程。"""
    if st.get("is_day") is True and not is_night_shelter_window(st):
        return rules._ready_restricted_work(NightShelter.for_food_cover(), state)
    return rules._try_make("night_shelter", {}, state)


def _cover_phase(state, st: Mapping) -> tuple:
    return (*state.world_scope(), st.get("is_day") is True)


def _cover_misses(state, st: Mapping) -> int:
    record = _COVER_MISSES.get(state)
    phase = _cover_phase(state, st)
    if record is None or record.get("phase") != phase:
        record = {"phase": phase, "misses": 0}
        _COVER_MISSES[state] = record
    return int(record["misses"])


def _note_cover_miss(state, st: Mapping) -> int:
    misses = _cover_misses(state, st) + 1
    _COVER_MISSES[state]["misses"] = misses
    return misses


def _day_food_safe(state, st: Mapping) -> bool:
    from .policy import _is_urgent_escape_hazard

    return (st.get("is_day") is True and not is_night_shelter_window(st)
            and food_hunt_stance_ready(st) and hostile_clear(st, SAFE_FOOD_CLEARANCE)
            and not _is_urgent_escape_hazard(state))


def low_food_work_release(state: State, st: Mapping) -> bool:
    """安全白天且仍有饱食时，补粮路线用尽后允许本地开局作业。"""
    return (float(st.get("food", 20)) > 0 and 0 < float(st.get("health", 20)) <= DESPERATE_HP
            and not state.in_safe_mode and not is_underground(state) and not state.is_in_sealed_shelter()
            and _day_food_safe(state, st))


def _choose_stocked_low_food_work(rules, state: State):
    from ..skills.iron import SmeltIron
    from .goals import check_item_expr
    from .side_iron import furnace_worksite
    from .starter_skills import starter_kit_stone_shortfall

    stock_only = SmeltIron.has_iron_input(state)
    # Without carried input, only reuse the iron skill's in-place surface mode.
    # A general smelt_iron order can start a shaft even when a nearby ore was seen.
    if stock_only or SmeltIron._start_check(state)[1]:
        furnace_ready, can_craft_locally = furnace_worksite(state, rules.station_client, check_table=True)
        if furnace_ready:
            if (work := rules._try_make("smelt_iron", {"stock_only": stock_only}, state)) is not None:
                card_hit("C-1591", "低血有木有石镐，冶炼随身铁料" if stock_only else "低血有木有石镐，只采原地露铁")
                return work
        elif can_craft_locally:
            if (work := rules._try_make("craft_gear", {"item": "furnace"}, state)) is not None:
                card_hit("C-1591", "低血有木有石镐，先就地合炉再炼铁")
                return work
    else:
        furnace_ready = check_item_expr(state, "@furnace_ready>=1")

    if (shortfall := starter_kit_stone_shortfall(state, furnace_ready=furnace_ready)) > 0:
        if (work := rules._try_make("mine_stone", {"count": shortfall}, state)) is not None:
            card_hit("C-1591", f"低血有木有石镐，改采开局套装缺少的 {shortfall} 块圆石")
            return work
    return None


def choose_low_food_work(rules, state: State, st: Mapping):
    """残血无粮、补粮与外迁都派不出去时，白天 16 格无敌就先推进本地作业。

    依据 C-1555：饱食 >0 不会饿死，原样空等 15 秒一次 food_recheck 只会让新号
    10 分钟拿不到木镐/石镐。真饿到 food==0 或附近有怪时仍交回补粮/避险。
    """
    from .policy import _SURVIVAL_SWORDS
    from .starter_skills import total_logs

    if not low_food_work_release(state, st):
        return None
    work = None
    try:
        if not any(state.count(sword) for sword in _SURVIVAL_SWORDS):
            work = rules._try_make("craft_gear", {"item": "stone_sword"}, state)
        if work is None and best_pickaxe(state) is None:
            for item in ("stone_pickaxe", "wooden_pickaxe", "crafting_table"):
                if (work := rules._try_make("craft_gear", {"item": item}, state)) is not None:
                    break
    except Replan:
        work = None
    if work is None:
        if total_logs(state) < OPENING_LOGS:
            work = rules._try_make("gather_wood", {"count": OPENING_LOGS}, state)
        else:
            if best_pickaxe(state) in STONE_OR_BETTER_PICKS:
                work = _choose_stocked_low_food_work(rules, state)
            if work is None:
                card_hit("C-1591", "原木已够且暂无可派本地作业，跳过兜底砍树")
    if work is not None:
        card_hit("C-1555", f"残血无粮但白天 16 格无敌：先做 {work.name}，不做 food_recheck 空等")
    return work


def choose_hunger_guard(rules, state: State, *, st: Mapping | None = None, shelter=None):
    """夹在紧急脱险之后、任何主动目标之前：残血无粮/重生无粮先封口或先补粮。"""
    from .policy import PlanDecision

    st = state.snapshot() if st is None else st
    if (st.get("ready") is False or st.get("alive") is False or state.in_safe_mode
            or st.get("is_sleeping") or state.get_in_wall() is not None
            or st.get("on_ground") is False
            or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))):
        return None
    from .policy import _is_urgent_escape_hazard

    if _is_urgent_escape_hazard(state) or not hostile_clear(st, 8.0):
        return None  # 贴脸怪/物理险情仍由安全层抢占，封口或补粮不能顶掉逃命。
    if shelter is None:
        shelter = shelter_at_stance(state, st)
    if shelter is not None:
        return None  # 已在封口内：由现有避难作业负责进食、等待和天亮开口。
    desperate = desperate_no_food(state, st)
    respawn = respawn_without_food(state, st)
    pending = state.respawn_corpse
    if pending is not None and pending[:2] == (state.death_epoch, state.world_scope()[0]):
        return None  # 紧急层先捡尸；食物或装备可能就在尸体上，本守卫不抢派。
    if not (desperate or respawn):
        return None
    if respawn and night_respawn_eligible(state):
        return None  # 夜间无甲无镐的重生速埋由既有紧急避险通道负责，本守卫不抢派。
    day_safe = _day_food_safe(state, st)
    if not day_safe and recent_hungry_pit_exit(state):
        return None  # 残血出坑短搜失败后由既有 handoff 决定是否再挖，避免原地重封死循环。

    if is_underground(state):
        if desperate and day_safe:
            decision = rules._choose_surface_return(state, "残血无粮，停止井下作业先返表补粮", safety_return=True)
            if decision.skill is not None:
                card_hit("C-1515", "残血无粮，白天 16 格无敌怪时先返表补粮")
                return decision
        if desperate:
            seal = rules._choose_dusk_mine_seal(state, st)
            if seal is not None:
                card_hit("C-1515", "残血无粮，井下就地封口等天亮再补粮")
                return seal
        return None

    if respawn:
        if not day_safe:
            cover = _cover_skill(rules, state, st)
            if cover is not None:
                card_hit("C-1515", "夜死重生无粮，先就地封口等天亮")
                return PlanDecision(cover, "rule", "重生无粮且非白天安全窗口，先封口避险", objective_deferred=True)
            return None
        if _camp_food_stock(state) and withdraw_targets(state, max_eye_dist=32.0):
            withdraw = rules._try_make("manage_camp_chest", {"mode": "withdraw"}, state)
            if withdraw is not None:
                card_hit("C-1515", "重生无粮，先回营地箱取熟食")
                return PlanDecision(withdraw, "rule", "重生无粮，先取营地存粮", objective_deferred=True)
        if not rules._food_search.region_search_blocked(state):
            gather = rules._try_make("gather_food", {
                "target_restore": TWO_DAY_FOOD_RESTORE, "cook": True, "hunt": True,
            }, state)
            if gather is not None:
                card_hit("C-1515", "重生无粮，第一件事先补粮再挖矿采木")
                return PlanDecision(gather, "rule", "重生无粮，第一件事先补粮", objective_deferred=True)
        return None

    misses = 0
    if day_safe:
        carried = choose_carried_food(rules, state, st)
        if carried is not None:
            return carried
        if rules._food_search.needs_wide_search(state):
            gather = rules._ready_restricted_work(GatherFood.for_wide_search(allow_low_hp=True), state)
            reason = "残血无粮，白天安全宽域补粮"
        else:
            gather = rules._try_make("gather_food", {
                "target_restore": 8, "cook": True, "hunt": True,
            }, state)
            reason = "残血无粮，白天安全近场补粮"
        if gather is not None:
            card_hit("C-1515", "残血无粮且白天 16 格无敌怪，先补粮")
            return PlanDecision(gather, "rule", reason, objective_deferred=True)
        # should_open_shelter 会在这个安全窗口把 food_cover 立刻挖开。
        # ep-001063 t=132..258：反复封口/开口；只在确实需要掩体时才尝试封口。
        card_hit("C-1570", "白天 16 格无敌且补粮派不出去：不再原地封口（天亮会立刻挖开），改走外迁/常规作业")
    else:
        cover = _cover_skill(rules, state, st)
        if cover is not None:
            _COVER_MISSES[state] = {"phase": _cover_phase(state, st), "misses": 0}
            card_hit("C-1515", "残血无粮又无法安全补粮，就地挖洞封口")
            return PlanDecision(cover, "rule", "残血无粮先封口，天亮且 16 格无敌再补粮", objective_deferred=True)
        misses = _note_cover_miss(state, st)
    if st.get("is_day") is True:
        # Cover prechecks can fail at run time after dispatch. Before waiting on food_recheck,
        # offer the two relocation routes the ordinary planner would use; a blocked survey must
        # not leave only a bare idle that never escalates.
        if (scout := choose_food_scout(rules, state, st)) is not None:
            card_hit("C-1549", "残血无粮且封口不可行，先短程换位寻粮")
            return PlanDecision(scout, "rule", "残血无粮：封口不可行，换站位继续寻粮",
                                objective_deferred=True, environment_recovery=True)
        if (survey := choose_food_survey(rules, state, st)) is not None:
            card_hit("C-1549", "残血无粮，短探仍不可用，派扇区外迁寻粮")
            return PlanDecision(survey, "rule", "残血无粮：短探不可用，分扇区外迁寻粮",
                                objective_deferred=True, environment_recovery=True)
        if day_safe and float(st.get("food", 0)) > 0:
            card_hit("C-1579", "白天安全且仍有饱食，补粮和两条外迁受阻后交回常规作业")
            card_hit("C-1555", "白天 16 格无敌但补粮/换位/外迁都派不出：不再空等，交回常规作业")
            return None
        if misses >= _COVER_MISS_LIMIT:
            card_hit("C-1555", f"封口连续 {misses} 次不可行：不再空等，照常砍树/做木镐/做石剑")
            return None
        card_hit("C-1549", "残血无粮：封口不可行且两条外迁路线都不可用，标记环境停滞等脱困")
        card_hit("C-1515", "残血无粮：封口暂不可行，暂停外出作业短等")
        return PlanDecision(None, "idle", "残血无粮：暂停挖矿采木探索，等待补粮或封口条件",
                            objective_deferred=True, idle_wake_on=FOOD_RECHECK_WAKE, env_stalled=True,
                            cooldown_remaining_s=FOOD_RECHECK_S)
    return None  # 夜间或日相未知：交回现有夜间避险/安全层，不改它原有优先级。
