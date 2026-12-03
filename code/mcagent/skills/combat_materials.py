"""P4 在纯快照上选定一种武器/弹药路线，并声明该路线的实际物资。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..cardhit import card_hit
from ..runtime import Replan
from .recipes import RECIPES, _ingredient_items, craft_recipe

SWORDS = tuple(f"{tier}_sword" for tier in ("netherite", "diamond", "iron", "copper", "stone", "golden", "wooden"))
ARROWS = ("arrow", "spectral_arrow", "tipped_arrow")
ROCKET = "firework_rocket"
AMMO = (*ARROWS, ROCKET)
_PLANKS = _ingredient_items("#planks")
MaterialPlan = tuple[tuple[str, int, str], ...]


@dataclass(frozen=True)
class Loadout:
    weapon: str
    ammo: str | None
    crafts: tuple[tuple[str, int], ...]
    materials: MaterialPlan
    reserve_fishing_strings: bool


def carried_sword(state):
    return next((weapon for weapon in SWORDS if state.count(weapon) > 0), None)


def _reserve_stock(state, variants, amount, requirements):
    for material in variants:
        used = min(amount, max(0, state.count(material) - requirements[material]))
        if used:
            requirements[material] += used
            amount -= used
        if not amount:
            break
    return amount


def _reserve_recipe(state, item, crafting, requirements):
    """批次内原料折算到开工前库存；只选定实际木板类型。"""
    for ingredient, count in RECIPES[item].ingredients:
        if ingredient not in crafting:
            variants = _ingredient_items(ingredient)
            remaining = _reserve_stock(state, variants, count, requirements)
            if remaining:
                requirements[variants[0]] += remaining


def _crossbow_wood_prep(state, requirements):
    # 木板既供绊线钩又供木棍；先合计，不能让两步分别花掉同一份库存。
    sticks = requirements.pop("stick", 0)
    planks = sum(requirements.pop(item, 0) for item in _PLANKS)
    missing_sticks = _reserve_stock(state, ("stick",), sticks, requirements)
    stick_recipe = RECIPES["stick"]
    planks += (missing_sticks + stick_recipe.output - 1) // stick_recipe.output * stick_recipe.ingredients[0][1]
    missing_planks = _reserve_stock(state, _PLANKS, planks, requirements)
    crafts = []
    for item in _PLANKS:
        if not missing_planks:
            break
        recipe = RECIPES[item]
        (tag, count), = recipe.ingredients
        batches = (missing_planks + recipe.output - 1) // recipe.output
        inputs = batches * count
        remaining = _reserve_stock(state, _ingredient_items(tag), inputs, requirements)
        produced = (inputs - remaining) // count * recipe.output
        if produced:
            crafts.append((item, state.count(item) + produced))
            missing_planks = max(0, missing_planks - produced)
    if missing_planks:
        requirements[_PLANKS[0]] += missing_planks
    if missing_sticks:
        crafts.append(("stick", sticks))
    return crafts


def _loadout(state, weapon, ammo, *, reserve_fishing_strings=True):
    crafts = []
    borrowed = []
    required = Counter()
    if state.count(weapon) > 0:
        borrowed.append((weapon, 1, "borrow"))
    else:
        if weapon == "crossbow" and state.count("tripwire_hook") == 0:
            crafts.append("tripwire_hook")
        crafts.append(weapon)
    if ammo is not None:
        if state.count(ammo):
            required[ammo] = 1
        else:
            crafts.append("arrow")
    for item in crafts:
        _reserve_recipe(state, item, crafts, required)
    prep = _crossbow_wood_prep(state, required) if weapon == "crossbow" and crafts else []
    materials = tuple((item, amount, "consume") for item, amount in required.items())
    return Loadout(weapon, ammo, (*prep, *((item, 1) for item in crafts)), (*borrowed, *materials),
                   reserve_fishing_strings)


def _shortages(state, plan):
    missing = [(item, amount - state.count(item)) for item, amount, _ in plan.materials
               if amount > state.count(item)]
    if (plan.reserve_fishing_strings and not state.count("fishing_rod")
            and (string := next((amount for item, amount, _ in plan.materials if item == "string"), 0))
            and state.count("string") < string + 2):
        missing = [(item, amount) for item, amount in missing if item != "string"]
        missing.append(("string（含给钓竿留的 2 根）", string + 2 - state.count("string")))
    return missing


def shield_plan(state):
    return _loadout(state, "shield", None)


def _ammo_for(state, weapon, *, arrows_only):
    compatible = AMMO if weapon == "crossbow" else ARROWS
    carried = [item for item in compatible if state.count(item)]
    if not carried:
        return "arrow"
    if len(carried) != 1 or (arrows_only and carried[0] == ROCKET):
        return None
    return carried[0]


def ranged_plan(state, *, crossbow_only):
    """§4.7 未说明自动选弹优先序。无法唯一预留时切换计划或退出。"""
    weapons = ("crossbow",) if crossbow_only else ("crossbow", "bow")
    weapons = sorted(weapons, key=lambda item: not state.count(item))
    plans = []
    for weapon in weapons:
        ammo = _ammo_for(state, weapon, arrows_only=not crossbow_only)
        if ammo is None:
            continue
        plan = _loadout(state, weapon, ammo, reserve_fishing_strings=not crossbow_only)
        if not _shortages(state, plan):
            return plan
        plans.append(plan)
    return plans[0] if plans else None


def crossbow_shot_ready(state) -> bool:
    """只给随身已有可唯一声明的弹药提权，不把现场合箭算作现成。"""
    if state.inventory_dirty or not any(state.count(item) for item in AMMO):
        return False
    plan = ranged_plan(state, crossbow_only=True)
    return plan is not None and not _shortages(state, plan)


def crossbow_wood_ready(state) -> bool:
    ammo = _ammo_for(state, "crossbow", arrows_only=False)
    if ammo is None:  # 弹药歧义不是补木能解决的。
        return True
    plan = _loadout(state, "crossbow", ammo, reserve_fishing_strings=False)
    return not any(item in _PLANKS or item == "stick" for item, _ in _shortages(state, plan))


def blocked_loadout(state, plan):
    if plan is None:
        return "兼容弹药种类不唯一或当前只有烟花，无法声明本次弹药"
    missing = _shortages(state, plan)
    if missing:
        summary = "、".join(f"{amount} 个 {name}" for name, amount in missing)
        return f"战斗备料还缺 {summary}"
    return ""


def prepare_loadout(ex, state, plan):
    reason = blocked_loadout(state, plan)
    if reason:
        raise Replan(reason)
    for item, goal_qty in plan.crafts:
        if plan.weapon == "crossbow" and (item in _PLANKS or item == "stick"):
            card_hit("C-604", f"弩备料：用随身木料合成 {item}")
        if (item == "crossbow" and not plan.reserve_fishing_strings and not state.count("fishing_rod")
                and state.count("string") < 4):
            card_hit("C-604", "扣下悬刀按实际配方用线，不额外预留钓竿用线")
        yield from craft_recipe(ex, state, item, goal_qty=goal_qty)
    if not state.count(plan.weapon) or (plan.ammo is not None and not state.count(plan.ammo)):
        raise Replan("备料后未在背包确认武器和弹药")
