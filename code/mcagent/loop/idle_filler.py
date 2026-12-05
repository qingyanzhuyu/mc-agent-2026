"""Ordered last-resort work; normal dispatch and safety get the first refusal."""
from __future__ import annotations

import math
import time

from ..cardhit import card_hit
from ..planner.skill_choice import meets_verification
from ..skills.camp_plan import empty_slot_count
from ..skills.furnace_lease import best_fuel_for
from ..skills.idle_work import (
    IdleCook, IdleGear, IdleOre, IdleSeeds, IdleWood, idle_spare_pick_worksite_ready, idle_surface_threat_clear,
)
from ..skills.iron import SmeltIron, carried_iron_input_count
from ..skills.items import bare, best_pickaxe, stack_remaining_durability
from ..skills.mine_return import mine_exit_recovery_active
from ..skills.night_mine_branch import NightMineBranch
from ..skills.night_shelter import (hostile_clear, is_night_shelter_window, pending_shelter_entry,
                                   shelter_at_stance, shelter_static_allowed)
from ..skills.recipes import craft_window_backoff_reason
from ..skills.shelter_work import shelter_food_ready
from ..skills.sightline import block_cell
from ..skills.surface_return import is_underground
from ..skills.survival_farm import _held_hoe, wheat_seed_search_ready
from ..skills.survival_food import (_is_food_prey, food_hunt_stance_ready, inventory_food_restore,
                                    raw_meat_count)
from .context import is_daytime
from .starter_skills import total_cobble, total_logs

FILLER_BUDGET_S = 30.0
FILLER_MIN_GAP_S = 1.0
FILLER_MIN_COOLDOWN_S = 8.0
HEALTH_RECOVERY_WAKES = frozenset(("health_recovered", "food_or_health_recovered"))
_LOCAL_MISS_S = 90.0
_NEAR_PREY = 8
_FOOD_STOCK = 12


def safe_to_fill(state, *, recovery_hold=False):
    st = state.snapshot()
    intent = state.safety_intent
    waiting_for_recovery = (
        recovery_hold and isinstance(intent, dict) and intent.get("severity") == "soft"
        and (intent.get("kind") == "heal" or (intent.get("kind") == "eat" and intent.get("has_food") is False))
    )
    if not (state.world_scope()[0] == "overworld" and st.get("ready") is True and st.get("alive") is True
            and st.get("pos") is not None and food_hunt_stance_ready(st) and state.hp > 0
            and not (state.in_safe_mode or (intent and not waiting_for_recovery) or state.get_in_wall() is not None
                     or state.get_recent_hurt(max_age_s=5.0) or state.has_contact_fire(st)
                     or st.get("is_sleeping") or pending_shelter_entry(state, st) or mine_exit_recovery_active(state))):
        return False
    if recovery_hold:
        return not state.get_active_escape() and idle_surface_threat_clear(state, st)
    if state.hp < 10:
        return False
    if shelter_at_stance(state, st) is not None or is_underground(state):
        return True
    if is_night_shelter_window(st) or is_daytime(state) is not True:
        return False
    if not idle_surface_threat_clear(state, st):
        if hostile_clear(st, 12):
            card_hit("C-795", "白天地表补给退让：16 格内敌怪或 15 秒内受伤")
        return False
    return True


def idle_filler_site(state, skill):
    """Record the origin of local work, not where a failed pickup left the bot."""
    if not isinstance(skill, (IdleSeeds, IdleWood)) or (pos := state.st.get("pos")) is None:
        return None
    x, _, z = block_cell(pos)
    return state.world_scope(), x // 16, z // 16, skill.name


def record_idle_filler_miss(state, site, now):
    if site is None or state.world_scope() != site[0]:
        return
    misses = getattr(state, "_idle_filler_misses", None)
    if misses is None:
        misses = state._idle_filler_misses = {}
    for key in tuple(misses):
        if key[0] != site[0] or misses[key] <= now:
            del misses[key]
    misses[site] = now + _LOCAL_MISS_S
    card_hit("C-795", f"{site[-1]} 未找到补给，本区块仅暂停该填充活 90 秒")


def _low_stone_pick(state):
    total = 0
    for stack in state.inventory.get("items") or ():
        if bare(stack.get("name")) == "stone_pickaxe":
            remaining = stack_remaining_durability(stack)
            if remaining is None:
                return False
            total += max(0, remaining) * stack.get("count", 1)
    return total < 30


def _nearby_prey(state, pos):
    return any(_is_food_prey(row) and abs(row["pos"][1] - pos[1]) <= 2
               and math.dist(row["pos"], pos) <= _NEAR_PREY
               for scan in state.recent_entity_observations(after=time.monotonic() - 5)
               for row in scan.rows)


def _internal(rules, state, skill):
    if (misses := getattr(state, "_idle_filler_misses", None)) and (
            misses.get(idle_filler_site(state, skill), 0.0) > rules._clock()):
        return None
    if (meets_verification(type(skill), rules.min_verified) and not rules.brake_blocks(skill.name, state)
            and not skill.is_cooling(state)):
        return skill
    return None


def _stock_iron_work(rules, state):
    if state.count("furnace") and (count := min(3, carried_iron_input_count(state))):
        if best_fuel_for(state, count, allow_lava_bucket=False) is not None:
            return rules._try_make(SmeltIron.name, {"count": count, "stock_only": True}, state)
    return None


def choose_held_loop_work(rules, state, held):
    """Use the cheapest eligible work after strategy has no dispatchable replacement."""
    if state.inventory_dirty or not safe_to_fill(state):
        return None
    st = state.st

    def make(name, args):
        if name not in held and (skill := rules._try_make(name, args, state)) is not None and skill.goal not in held:
            return skill
        return None

    if is_night_shelter_window(st):
        if (branch := make(NightMineBranch.name, {})) is not None:
            return branch  # Its own preflight requires a verified, workable seal at night.
    if (info := shelter_at_stance(state, st)) is not None:
        return make("drop_junk", {}) if shelter_static_allowed(state, st, info) else None
    if not hostile_clear(st, 12):
        return None
    if (junk := make("drop_junk", {})) is not None:
        return junk
    if is_night_shelter_window(st) or is_underground(state) or empty_slot_count(state) == 0:
        return None
    if (SmeltIron.name not in held and (smelt := _stock_iron_work(rules, state)) is not None
            and smelt.goal not in held):
        return smelt
    if (stone := make("mine_stone", {"count": 1})) is not None:
        return stone
    return make("gather_wood", {"count": 1}) if "prep_wood" not in held and total_logs(state) < 8 else None


def choose_idle_work(rules, state, *, night_hold, recovery_hold=False, immediate=False):
    if state.inventory_dirty or not safe_to_fill(state, recovery_hold=recovery_hold):
        return None
    st = state.snapshot()
    can_add = empty_slot_count(state) != 0
    stone, sticks = total_cobble(state), state.count("stick")
    needs_pick = _low_stone_pick(state) and stone >= 3 and sticks >= 2

    def gear(item):
        if not craft_window_backoff_reason(state, item):
            return _internal(rules, state, IdleGear(item=item, stationary=recovery_hold))
        return None

    if recovery_hold:
        if can_add and "gather_food" in rules.registry:
            cook = IdleCook()
            if cook.can_start(state) and (skill := _internal(rules, state, cook)) is not None:
                return skill
        if can_add:
            if needs_pick and (skill := gear("stone_pickaxe")) is not None:
                return skill
            if stone >= 8 and not state.count("furnace") and (skill := gear("furnace")) is not None:
                return skill
            if stone >= 2 and sticks >= 1 and not state.count("stone_sword"):
                if (skill := gear("stone_sword")) is not None:
                    return skill
        return rules._try_make("drop_junk", {}, state)

    if (info := shelter_at_stance(state, st)) is not None:
        if not shelter_static_allowed(state, st, info):
            return None
        if (can_add and (raw_meat_count(state) or state.count("kelp"))
                and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
                and shelter_food_ready(state, st, info)):
            cook = rules._try_make("gather_food", {"cook": True, "hunt": False, "shelter_only": True}, state)
            if cook is not None:
                card_hit("C-795", "无可派技能时洞内合工具烤食物：烤食物")
                return cook
        if can_add:
            has_table = (not info.get("craft_worksite_blocked") and (
                "crafting_table" in info.get("work_stations", {}) or state.count("crafting_table")))
            if has_table and needs_pick and (skill := gear("stone_pickaxe")) is not None:
                card_hit("C-795", "无可派技能时洞内合工具烤食物：备用石镐")
                return skill
            if (has_table and stone >= 2 and sticks >= 1 and not state.count("stone_sword")
                    and (skill := gear("stone_sword")) is not None):
                card_hit("C-795", "无可派技能时洞内合工具烤食物：备用石剑")
                return skill
            if (state.count("torch") < 4 and sticks >= 1 and (state.count("coal") or state.count("charcoal"))
                    and (skill := gear("torch")) is not None):
                card_hit("C-795", "无可派技能时洞内合工具烤食物：火把")
                return skill
        return rules._try_make("drop_junk", {}, state)

    if night_hold or not hostile_clear(st, 12):
        return None
    if is_underground(state):
        can_carve = can_add and bool(best_pickaxe(state))
        if can_add and needs_pick:
            if not idle_spare_pick_worksite_ready(state, st, rules.station_client, can_carve=can_carve):
                card_hit("C-890", "无可达工作台且不能就地备台，跳过填充补镐")
            elif (skill := gear("stone_pickaxe")) is not None:
                card_hit("C-795", "无可派技能时地下补低耐久石镐")
                return skill
        if can_carve and (ore := _internal(rules, state, IdleOre())) is not None and ore.can_start(state):
            return ore
        return None

    if immediate and can_add and (smelt := _stock_iron_work(rules, state)) is not None:
        card_hit("C-1343", "原 C-1315：空档仅冶炼已携带的铁料，不另开采矿行程")
        return smelt

    logs = total_logs(state)
    if can_add and logs < 8:
        wood = rules._try_make("gather_wood", {"count": 2}, state)
        if wood is not None:
            card_hit("C-795", "无可派技能时地表补木补粮：补原木")
            return wood
        if (not logs and "gather_wood" in rules.registry and not rules.brake_blocks("gather_wood", state)
                and (wood := _internal(rules, state, IdleWood())) is not None):
            return wood
    if can_add and inventory_food_restore(state) < _FOOD_STOCK and _nearby_prey(state, st["pos"]):
        hunt = rules._try_make("gather_food", {"hunt": True, "cook": False, "target_restore": _FOOD_STOCK}, state)
        if hunt is not None:
            hunt.idle_hunt_radius = _NEAR_PREY
            card_hit("C-795", "无可派技能时地表补木补粮：附近畜群")
            return hunt
    if can_add and "plant_seed" in rules.registry:
        seeds = state.count("wheat_seeds")
        if seeds:
            if seeds < 3 and _held_hoe(state):
                card_hit("C-836", "已有一粒小麦种子，不再凑三粒")
        elif "minecraft:husbandry/plant_seed" in rules.completed_advancements and not _held_hoe(state):
            card_hit("C-836", "播种进度已完成且无锄，跳过填充采种")
        elif wheat_seed_search_ready(state) and (skill := _internal(rules, state, IdleSeeds())) is not None:
            card_hit("C-795", "无可派技能时白天地表采种子")
            return skill
    return rules._try_make("drop_junk", {}, state)
