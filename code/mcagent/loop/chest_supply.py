"""Resolve policy material needs to concrete desired bag counts for chest withdrawals."""
from __future__ import annotations

from collections.abc import Iterator
import math

from ..runtime import State
from ..skills.combat_materials import ranged_plan
from ..skills.furnace_lease import EXTENDED_FUEL_BURNS
from ..skills.iron import BASE_FUELS
from ..skills.items import best_pickaxe
from ..skills.recipes import RECIPES
from .goals import STONE_OR_BETTER_PICKS, eval_item_expr
from .starter_skills import ALL_LOGS, ALL_PLANKS, can_afford_gear, known_gear_table, total_cobble, total_logs, total_planks

_PICK_PREP_RECIPES = {
    "@wood_for_pickaxe": "wooden_pickaxe",
    "@pickaxe_prep_ready": "wooden_pickaxe",
    "@stone_pick_prep_ready": "stone_pickaxe",
}
_STARTER_RECIPES = frozenset({"wooden_pickaxe", "stone_pickaxe", "stone_sword", "furnace", "crafting_table"})


def wood_requests(state: State, missing_planks: int) -> dict[str, int]:
    """Translate a wood-equivalent deficit to desired carried totals of concrete materials."""
    if missing_planks <= 0:
        return {}
    logs = math.ceil(missing_planks / 4)
    return {
        **{log: state.count(log) + logs for log in ALL_LOGS},
        **{plank: state.count(plank) + missing_planks for plank in ALL_PLANKS},
    }


def material_requests(state: State, requirement: str) -> dict[str, int]:
    ready, carried, target, _ = eval_item_expr(state, requirement)
    if ready:
        return {}
    missing = target - carried
    items = requirement.partition(">=")[0].strip()
    if items.startswith("@diamond_pick_ready:"):
        _, _, items = items.removeprefix("@diamond_pick_ready:").partition(":")
    items = items.removeprefix("@ranged_weapon_or:").removeprefix("@crossbow_or:")
    if items in ("@wood_equiv", "@bed_wood"):
        return wood_requests(state, missing)
    if items in ("@logs", "@planks"):
        names = ALL_LOGS if items == "@logs" else ALL_PLANKS
        return {name: state.count(name) + missing for name in names}
    if items.startswith("@stick_stock:"):
        need = int(items.removeprefix("@stick_stock:"))
        return {"stick": need, **wood_requests(state, 2 - total_planks(state) - 4 * total_logs(state))}
    if items == "@crossbow_wood" and (plan := ranged_plan(state, crossbow_only=True)):
        planks = sum(max(0, count - state.count(item)) for item, count, _ in plan.materials
                     if item.endswith("_planks"))
        requests = wood_requests(state, planks)
        for item, count in plan.crafts:
            if item == "stick":
                requests[item] = count
        return requests
    gear = _PICK_PREP_RECIPES.get(items, items.partition("@gear_ready:")[2])
    if gear in _STARTER_RECIPES:
        recipe = RECIPES[gear]
        ingredients = dict(recipe.ingredients)
        stone_missing = ingredients.get("#stone_crafting_materials", 0) - total_cobble(state)
        if stone_missing > 0:
            return {name: state.count(name) + stone_missing for name in ("cobblestone", "cobbled_deepslate")}
        table_planks = 4 if recipe.requires_table and not known_gear_table(state) else 0
        sticks = ingredients.get("stick", 0)
        planks = ingredients.get("#planks", 0) + table_planks
        if sticks > state.count("stick"):
            planks += 2
        requests = wood_requests(state, planks - total_planks(state) - 4 * total_logs(state))
        if table_planks:
            requests["crafting_table"] = 1
        if sticks > state.count("stick"):
            requests["stick"] = sticks
        return requests
    # Literal alternatives share the missing count; request an actual item, never a tag or an alias.
    names = items.split("|")
    if not all(name.isidentifier() for name in names):
        return {}
    requests = {name: state.count(name) + missing for name in names}
    if items in ("fishing_rod|string", "bow|string"):
        requests[items.partition("|")[0]] = 1
        if items == "bow|string":
            requests["crossbow"] = 1
    if items == "stick" and not can_afford_gear(state, "stick"):
        requests.update(wood_requests(state, 2 - total_planks(state) - 4 * total_logs(state)))
    return requests


def smelting_requests(state: State, count: int) -> Iterator[dict[str, int]]:
    """Use known ore before prospecting and known fuel for the intended batch."""
    raw = state.count("raw_iron") + 9 * state.count("raw_iron_block")
    if not raw:
        yield {"raw_iron": count, "raw_iron_block": math.ceil(count / 9)}
        if best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            return
    # Furnace fuel burns whole batches. A regular log can be crafted to four planks before loading.
    capacity = sum(int(state.count(name) * (6 if name in ALL_LOGS else burn))
                   for name, burn in EXTENDED_FUEL_BURNS.items())
    if (missing := (min(count, raw) if raw else count) - capacity) > 0:
        yield {name: state.count(name) + math.ceil(2 * missing / (12 if name in ALL_LOGS else units))
               for name, units in BASE_FUELS}
