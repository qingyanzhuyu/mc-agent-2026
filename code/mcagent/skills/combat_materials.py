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
_ARROW_INPUTS = tuple((item, count, "consume") for item, count in RECIPES["arrow"].ingredients)
MaterialPlan = tuple[tuple[str, int, str], ...]


@dataclass(frozen=True)
class Loadout:
    weapon: str
    ammo: str | None
    crafts: tuple[tuple[str, int], ...]
    materials: MaterialPlan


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


def _wood_prep(state, requirements):
    # 木板既可供绊线钩又可供木棍；先合计，不能分别花掉同一份库存。
    sticks = requirements.pop("stick", 0)
    planks = requirements.pop("#planks", 0) + sum(requirements.pop(item, 0) for item in _PLANKS)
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


def _loadout(state, weapon, ammo):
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
    prep = _wood_prep(state, required) if crafts and (weapon == "crossbow" or borrowed) else []
    materials = tuple((item, amount, "consume") for item, amount in required.items())
    return Loadout(weapon, ammo, (*prep, *((item, 1) for item in crafts)), (*borrowed, *materials))


def _shortages(state, plan):
    return [(item, amount - state.count(item)) for item, amount, _ in plan.materials
            if amount > state.count(item)]


def shield_plan(state):
    return _loadout(state, "shield", None)


def bow_prep_plan(state):
    if not state.count("bow"):
        plan = _loadout(state, "bow", None)
        if not _shortages(state, plan):
            return plan
    return None


def _ammo_for(state, weapon, *, arrows_only):
    compatible = AMMO if weapon == "crossbow" else ARROWS
    carried = [item for item in compatible if state.count(item)]
    if not carried:
        return "arrow"
    if len(carried) != 1 or (arrows_only and carried[0] == ROCKET):
        return None
    return carried[0]


def ranged_plan(state, *, crossbow_only, allow_bow_prep=False):
    """§4.7 未说明自动选弹优先序。无法唯一预留时切换计划或退出。"""
    # Reuse a carried crossbow for both advancements; otherwise prefer the cheaper bow.
    weapons = ("crossbow",) if crossbow_only else (
        ("crossbow", "bow") if state.count("crossbow") else ("bow", "crossbow")
    )
    plans = []
    for weapon in weapons:
        ammo = _ammo_for(state, weapon, arrows_only=not crossbow_only)
        if ammo is None:
            continue
        plan = _loadout(state, weapon, ammo)
        if not _shortages(state, plan):
            return plan
        plans.append(plan)
    if allow_bow_prep and not crossbow_only and (prep := bow_prep_plan(state)) is not None:
        return prep
    return plans[0] if plans else None


def arrow_craft_plan(state):
    """一批普通箭的实际原料与步骤；烟花不能替代箭。"""
    if (state.inventory_dirty or not state.count("flint") or not state.count("feather")
            or any(state.count(item) for item in ARROWS)):
        return None
    if state.count("stick"):
        return (("arrow", 1),), _ARROW_INPUTS
    required = Counter(stick=1)
    wood = _wood_prep(state, required)
    if any(state.count(item) < count for item, count in required.items()):
        return None
    materials = tuple((item, count, "consume") for item, count in required.items())
    return (*wood, ("arrow", 1)), (*materials, *(row for row in _ARROW_INPUTS if row[0] != "stick"))


def craftable_arrow_ready(state) -> bool:
    """无现成箭时，快照库存能否备出一批普通箭。"""
    return arrow_craft_plan(state) is not None


def arrow_craft_blocker(state):
    from .combat_scene import gate_reason

    return gate_reason(state, state.snapshot()) or (
        "" if craftable_arrow_ready(state) else "已有箭矢或缺少一批箭的原料"
    )


def prepare_arrows(ex, state):
    from .combat_scene import _safe_status

    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if (plan := arrow_craft_plan(state)) is None:
        raise Replan("箭矢库存或原料已变化，请重新规划")
    _safe_status(ex, state)
    for item, qty in plan[0]:
        result = yield from craft_recipe(ex, state, item, goal_qty=qty)
        if item == "arrow" and result["gained"]:
            card_hit("C-1227", "射箭前缺真箭，消耗随身原料完成一批箭矢")


def crossbow_shot_ready(state, *, reserve_iron=0) -> bool:
    """有唯一弹药或可就地合箭时，仍须验证整套弩备料。"""
    if state.inventory_dirty:
        return False
    has_ammo = any(state.count(item) for item in AMMO)
    if not has_ammo and not craftable_arrow_ready(state):
        return False
    plan = ranged_plan(state, crossbow_only=True)
    if plan is None or _shortages(state, plan):
        return False
    if reserve_iron and any(
        item == "iron_ingot" and amount + reserve_iron > state.count(item)
        for item, amount, _ in plan.materials
    ):
        return False
    if not has_ammo:
        card_hit("C-949", "现场合箭和弩共用材料校验通过，按可射击排序")
    return True


def crossbow_wood_ready(state) -> bool:
    ammo = _ammo_for(state, "crossbow", arrows_only=False)
    if ammo is None:  # 弹药歧义不是补木能解决的。
        return True
    plan = _loadout(state, "crossbow", ammo)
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
        if item == "crossbow" and not state.count("fishing_rod") and state.count("string") < 4:
            card_hit("C-604", "扣下悬刀按实际配方用线，不额外预留钓竿用线")
        elif item == "bow" and not state.count("fishing_rod") and state.count("string") < 5:
            card_hit("C-612", "弓按三根线的实际配方合成，不预留钓竿用线")
        crafted = yield from craft_recipe(ex, state, item, goal_qty=goal_qty)
        if plan.weapon == "bow" and item == "stick" and crafted["gained"]:
            card_hit("C-1407", "持弓缺箭时用随身木料合成箭用木棍")
        if item == "bow" and crafted["gained"]:
            card_hit('C-791', '拿到线后合弓射箭或合竿钓鱼')
    if not state.count(plan.weapon) or (plan.ammo is not None and not state.count(plan.ammo)):
        raise Replan("备料后未在背包确认武器和弹药")
