"""Ordered last-resort work; normal dispatch and safety get the first refusal."""
from __future__ import annotations

import math
import time

from ..cardhit import card_hit
from ..planner.skill_choice import meets_verification
from ..skills.furnace_lease import best_fuel_for
from ..skills.idle_work import IdleGear, IdleOre, IdleSeeds
from ..skills.camp_plan import empty_slot_count
from ..skills.items import bare, best_pickaxe, stack_remaining_durability
from ..skills.mine_return import mine_exit_recovery_active
from ..skills.night_shelter import (hostile_clear, is_night_shelter_window, pending_shelter_entry,
                                   shelter_at_stance, shelter_static_allowed)
from ..skills.recipes import craft_window_backoff_reason
from ..skills.shelter_work import shelter_food_ready
from ..skills.surface_return import is_underground
from ..skills.survival_farm import _held_hoe, wheat_seed_search_ready
from ..skills.survival_food import (_is_food_prey, food_hunt_stance_ready, inventory_food_restore,
                                    raw_meat_count)
from .context import is_daytime
from .starter_skills import total_cobble, total_logs

FILLER_BUDGET_S = 30.0
_NEAR_PREY = 8
_FOOD_STOCK = 12


def safe_to_fill(state):
    st = state.snapshot()
    return (state.world_scope()[0] == "overworld" and st.get("ready") is True and st.get("alive") is True
            and st.get("pos") is not None and food_hunt_stance_ready(st) and state.hp >= 10
            and not (state.in_safe_mode or state.safety_intent or state.get_in_wall() is not None
                     or state.get_recent_hurt(max_age_s=5.0) or state.has_contact_fire(st)
                     or st.get("is_sleeping") or pending_shelter_entry(state, st) or mine_exit_recovery_active(state)))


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
    if (meets_verification(type(skill), rules.min_verified) and not rules.brake_blocks(skill.name, state)
            and not skill.is_cooling(state)):
        return skill
    return None


def choose_idle_work(rules, state, *, night_hold):
    if state.inventory_dirty or not safe_to_fill(state):
        return None
    st = state.snapshot()
    can_add = empty_slot_count(state) != 0
    stone, sticks = total_cobble(state), state.count("stick")
    needs_pick = _low_stone_pick(state) and stone >= 3 and sticks >= 2

    def gear(item):
        if not craft_window_backoff_reason(state, item):
            return _internal(rules, state, IdleGear(item=item))
        return None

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
        if can_add and needs_pick and (skill := gear("stone_pickaxe")) is not None:
            card_hit("C-795", "无可派技能时地下补低耐久石镐")
            return skill
        if can_add and best_pickaxe(state):
            return _internal(rules, state, IdleOre())
        return None
    if is_night_shelter_window(st) or is_daytime(state) is not True:
        return None

    if can_add and total_logs(state) < 8 and (wood := rules._try_make("gather_wood", {"count": 2}, state)) is not None:
        card_hit("C-795", "无可派技能时地表补木补粮：补原木")
        return wood
    if can_add and inventory_food_restore(state) < _FOOD_STOCK and _nearby_prey(state, st["pos"]):
        hunt = rules._try_make("gather_food", {"hunt": True, "cook": False, "target_restore": _FOOD_STOCK}, state)
        if hunt is not None:
            hunt.idle_hunt_radius = _NEAR_PREY
            card_hit("C-795", "无可派技能时地表补木补粮：附近畜群")
            return hunt
    if (can_add and "plant_seed" in rules.registry and state.count("wheat_seeds") < 3
            and wheat_seed_search_ready(state)
            and (_held_hoe(state) or not state.count("wheat_seeds"))
            and (skill := _internal(rules, state, IdleSeeds())) is not None):
        card_hit("C-795", "无可派技能时白天地表采种子")
        return skill
    return rules._try_make("drop_junk", {}, state)
