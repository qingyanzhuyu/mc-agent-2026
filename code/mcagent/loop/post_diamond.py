"""Deterministic recovery when no ranked scoring step can be dispatched."""
from dataclasses import replace

from ..cardhit import card_hit
from ..skills.diamond import _already_has_gear
from ..skills.enchant import known_enchanting_table
from ..skills.iron import SmeltIron, has_ready_iron_lease
from ..skills.nether_mining import obsidian_work_hint
from ..skills.night_shelter import hostile_clear, is_night_shelter_window, safe_for_night_work
from ..skills.pick_budget import bucket_kit_priority
from ..skills.ruined_portal import ruined_portal_site
from ..skills.surface_return import is_underground
from ..skills.world_memo import memo_for
from .context import is_daytime
from .diamond_push import FULL_DIAMOND_ARMOR, diamond_cost, next_diamond_armor
from .goals import (
    PORTAL_OBSIDIAN_COUNT, _BUCKET_INGOTS, is_goal_achieved, is_goal_stopped_out,
    obsidian_pick_ready, portal_frame_supplied,
)
from .objective_opportunities import enchant_inputs_ready, enchant_preparation_ready

_PREPARATION_WAIT_MAX_S = 20.0
_DAYTIME_RECHECK_MAX_S = 15.0
_SURVEY_RETRY_S = 240.0
_SURVEY_BUDGET_S = 120.0
_SURVEY_ARGS = {"sectors": 4, "radius": 64}
ENCHANT_TABLE_OBSIDIAN_COUNT = 4


def known_lava(memo):
    # Landmarks and source rows both come from observed terrain. The skill rechecks source and access.
    dim = "overworld"
    return bool(memo.query("lava_source", dimension=dim) or memo.has_landmark("surface_lava", dimension=dim)
                or memo.has_landmark("lava", dimension=dim)
                or any(pool.sources for pool in memo.lava_pools(dimension=dim)))  # C-1529 ledger cells.


def obsidian_work_evidence(state):
    memo = memo_for(state)
    return (ruined_portal_site(state) is not None or bool(memo.query("obsidian", dimension="overworld"))
            or (state.count("water_bucket") > 0 and known_lava(memo)))


def _pending(rules, state, gid):
    goal = rules.ledger_map.get(gid)
    if (goal in rules.active_goals and gid not in rules._abandoned_goals
            and not is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed)
            and not is_goal_achieved(goal, state, rules.completed_advancements)):
        return goal
    return None


def needs_enchanting_table(state):
    return state.count("enchanting_table") == 0 and not known_enchanting_table(state)


def _preparation(rules, state, *, lava_survey_ready):
    """Yield skill, args, score owner, reason; use normal policy checks before dispatch."""
    memo = memo_for(state)
    lava = _pending(rules, state, "lava_bucket")
    obsidian = _pending(rules, state, "form_obsidian")
    enchant = _pending(rules, state, "enchant_item")
    portal = _pending(rules, state, "enter_the_nether")
    portal_stock = portal and not memo.has_active_portal(dimension="overworld")
    enchant_ready = enchant is not None and enchant_preparation_ready(state, state.st)
    table_missing = enchant is not None and needs_enchanting_table(state)
    needs_table = enchant_ready and table_missing
    stock = state.count("obsidian")
    count = ENCHANT_TABLE_OBSIDIAN_COUNT if needs_table and stock < ENCHANT_TABLE_OBSIDIAN_COUNT else (
        1 if obsidian and not stock else 0
    )
    target = memo.portal_obsidian_target()
    partial = target < PORTAL_OBSIDIAN_COUNT
    needs_portal_stock = portal_stock and stock < target
    batch_for_table = needs_portal_stock and not partial and table_missing
    portal_count = target + ENCHANT_TABLE_OBSIDIAN_COUNT if batch_for_table else target
    water, empty = state.count("water_bucket"), state.count("bucket")
    known = known_lava(memo)
    owner = next((goal for goal in (lava, obsidian, enchant if needs_table else None, portal) if goal), None)

    if owner and (lava or count or needs_portal_stock):
        if bucket_kit_priority(state):
            if state.count("iron_ingot") >= _BUCKET_INGOTS:
                yield "craft_iron_gear", {"item": "bucket"}, owner, "a: 合成空桶"
            elif SmeltIron.has_iron_input(state) or has_ready_iron_lease(state):
                yield "smelt_iron", {"count": _BUCKET_INGOTS - state.count("iron_ingot")}, owner, "a: 就地炼铁补桶"
        if empty and not water:
            if obsidian_work_hint(state):
                card_hit("C-1626", "钻石后备料有可采黑曜石线索，跳过装水派工")
            else:
                yield "mine_obsidian", {"fill_bucket": True}, owner, "b: 从近场或已知水源装水"
        if empty and lava and known and (water or empty > 1 or not (count or needs_portal_stock)):
            yield "fill_lava_bucket", {}, lava, "b: 从已观测岩浆点装桶"
        if (empty or water or state.count("lava_bucket")) and not known and lava_survey_ready:
            if lava or not obsidian_work_evidence(state):
                yield "survey_island", _SURVEY_ARGS, owner, "b: 四扇区搜索未知岩浆"
        if count and obsidian_pick_ready(state) and obsidian_work_evidence(state):
            trip_count = portal_count if batch_for_table else count
            if batch_for_table:
                card_hit("C-1620", f"首趟采集目标提高到 {trip_count} 块，同时备门框和附魔台")
            yield "mine_obsidian", {"count": trip_count}, obsidian or enchant, "c: 补齐首次黑曜石或附魔台材料"
    if enchant:
        if not state.count("lapis_lazuli") and is_underground(state):
            yield "night_mine_branch", {"item": "lapis_lazuli"}, enchant, "d: 矿道内补青金石"
    if enchant_ready:
        yield "gather_enchant_book_material", {}, enchant, "d: 按实测线索补制书原料"
        if enchant_inputs_ready(state, state.st):
            yield enchant.skill, enchant.args_dict, enchant, "d: 备齐附魔台并附魔一次"
    if portal:
        if not partial and needs_portal_stock and not count and obsidian_pick_ready(state) and obsidian_work_evidence(state):
            if batch_for_table:
                card_hit("C-1620", f"补门框采集目标提高到 {portal_count} 块，同时备附魔台")
            yield "mine_obsidian", {"count": portal_count}, portal, "c: 补齐下界门框黑曜石"
        if portal_frame_supplied(state) or (partial and obsidian_pick_ready(state)):
            yield portal.skill, portal.args_dict, portal, "e: 门框和点火物齐备，推进下界门"


def post_diamond_field_ready(state):
    st = state.st
    return (state.world_scope()[0] == "overworld" and not state.in_safe_mode and not state.is_in_sealed_shelter()
            and is_daytime(state) is True and not is_night_shelter_window(st) and st.get("on_ground") is True
            and hostile_clear(st, 12.0) and safe_for_night_work(state, st, clear_dist=12.0))


def post_diamond_daytime_recheck(decision):
    remaining = decision.cooldown_remaining_s
    if remaining is not None and 0.0 < remaining <= _DAYTIME_RECHECK_MAX_S:
        return decision
    card_hit("C-1222", "钻石后白天地表无可派兜底，最迟 15 秒复查")
    return replace(decision, cooldown_remaining_s=_DAYTIME_RECHECK_MAX_S)


def choose_post_diamond_preparation(rules, state, quota):
    from .policy import PlanDecision

    if not post_diamond_field_ready(state):
        return None
    surface = not is_underground(state)
    now = rules._clock()
    # A lava survey and a general survey use the same surface route and cooldown.
    lava_survey_ready = surface and now >= rules._post_diamond_survey_until
    cooling = float("inf")
    for name, args, owner, reason in _preparation(rules, state, lava_survey_ready=lava_survey_ready):
        if name == SmeltIron.name:
            skill, _, remaining, _ = rules._diagnose_supply(owner, f"iron_ingot>={_BUCKET_INGOTS}", name, args, state)
        elif name == "build_and_enter_portal":
            skill, _, remaining = rules._diagnose_goal_skill(owner, args, state)
        else:
            skill, _, remaining = rules._diagnose_skill(name, args, state)
        if skill is not None:
            if name == "survey_island":
                rules._post_diamond_survey_until = now + _SURVEY_RETRY_S
            card_hit("C-1021", reason)
            return PlanDecision(skill, "rule", reason, goal_work_for=owner.id,
                                environment_recovery=name == "survey_island",
                                work_budget_s=_SURVEY_BUDGET_S if name == "survey_island" else None)
        if remaining is not None and name != "survey_island":
            cooling = min(cooling, remaining)

    if state.count("diamond") < quota:
        skill, _, remaining = rules._diagnose_skill("mine_diamond", {"count": quota}, state)
        if skill is not None:
            card_hit("C-1021", f"钻石仅补到附魔台和备用镐预算 {quota}")
            return PlanDecision(skill, "rule", f"只补计分和备用镐所需的 {quota} 颗钻石")
        if remaining is not None:
            cooling = min(cooling, remaining)

    if not surface:
        return None  # Ordinary mine dispatch owns the walk back to the surface.
    if now >= rules._post_diamond_survey_until:
        survey, _, _ = rules._diagnose_skill("survey_island", _SURVEY_ARGS, state)
        if survey is not None:
            rules._post_diamond_survey_until = now + _SURVEY_RETRY_S
            card_hit("C-1021", "准备链均受阻，白天四扇区跨区块探索")
            return PlanDecision(survey, "rule", "准备链均受阻，白天四扇区跨区块探索",
                                environment_recovery=True, work_budget_s=_SURVEY_BUDGET_S)

    armor = _pending(rules, state, FULL_DIAMOND_ARMOR)
    if (armor and armor.id not in rules._hub_suspensions and (piece := next_diamond_armor(state)) is not None
            and (_already_has_gear(piece, state) or state.count("diamond") - quota >= diamond_cost(piece))):
        skill, _, _ = rules._diagnose_goal_skill(armor, {"item": piece}, state)
        if skill is not None:
            rules._last_selected_goal_id = armor.id
            card_hit("C-1021", f"准备链和探索暂不可用，仅用预算外钻石或库存补 {piece}")
            return rules._goal_decision(skill, "探索暂不可用，仅使用已有富余材料补甲")
    if 0.0 < cooling <= _PREPARATION_WAIT_MAX_S:
        return PlanDecision(None, "idle", "计分准备短暂退避，稍后复查",
                            cooldown_remaining_s=min(cooling, _PREPARATION_WAIT_MAX_S))
    if not lava_survey_ready:
        card_hit("C-1222", "四扇区体检仍退避且无即将就绪的准备，交还常规调度")
    return None
