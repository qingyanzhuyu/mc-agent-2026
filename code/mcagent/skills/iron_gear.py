"""Craft exact iron equipment using the shared vanilla recipe table."""
from __future__ import annotations

from ..runtime import Replan
from .base import Param, Skill, rec
from .camp_plan import armor_equip_slot_for
from .mine_return import ensure_crafting_table_ready
from .night_shelter import shelter_at_stance
from .recipes import (
    RECIPES,
    _ingredient_items,
    check_craft_window_backoff,
    craft_bag_counts,
    craft_recipe,
    crafting_table_unavailable,
    has_craft_materials,
    shelter_crafting_allowed,
)
from .registry import register
from .world_memo import ALL_LOG_BLOCKS


_GEAR = (
    "iron_pickaxe", "iron_boots", "iron_helmet", "iron_chestplate", "iron_leggings",
    "bucket", "shield", "iron_sword", "flint_and_steel", "shears", "compass",
)
_PLANK_ITEMS = tuple(item for item in RECIPES if item.endswith("_planks"))


def _gear_ingredients(item, state):
    for ingredient, qty in RECIPES[item].ingredients:
        if item == "iron_pickaxe" and ingredient == "stick" and state.count("stick") < qty:
            yield from RECIPES["stick"].ingredients
        else:
            yield ingredient, qty


def _affordable(item, state):
    for ingredient, qty in _gear_ingredients(item, state):
        available = sum(state.count(name) for name in _ingredient_items(ingredient))
        if ingredient == "#planks" and available < qty:
            available += 4 * sum(state.count(log) for log in ALL_LOG_BLOCKS)
        if available < qty:
            return False
    return True


def _can_craft(item, state, shelter):
    if not _affordable(item, state):
        return False
    if (shelter is None or not RECIPES[item].requires_table or state.count("crafting_table")
            or "crafting_table" in shelter.get("work_stations", {})):
        return True
    plank_cost = sum(qty for ingredient, qty in _gear_ingredients(item, state) if ingredient == "#planks")
    wood = sum(state.count(p) for p in _PLANK_ITEMS) + 4 * sum(state.count(log) for log in ALL_LOG_BLOCKS)
    return wood >= plank_cost + 4


@register
class CraftIronGear(Skill):
    name = "craft_iron_gear"
    description = "按配方核对铁料并制造指定装备、桶、盾或工具"
    params = {"item": Param(str, "指定成品", choices=_GEAR)}
    goal = "acq:{item}"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        shelter = shelter_at_stance(state, st)
        if shelter is not None and not shelter_crafting_allowed(state, st, shelter):
            return "避难所当前不适合继续制作铁器"
        if any(state.count(item) or _can_craft(item, state, shelter) for item in _GEAR):
            return ""
        return "缺少铁锭或配套材料，当前无法制作铁器"

    def can_start(self, state):
        item = self.args["item"]
        st = state.snapshot()
        shelter = shelter_at_stance(state, st)
        if shelter is not None and not shelter_crafting_allowed(state, st, shelter):
            return False
        return bool(state.count(item) or _can_craft(item, state, shelter))

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        item = args["item"]
        if state.count(item):
            return ()
        materials: dict[str, int] = {}
        for ingredient, count in _gear_ingredients(item, state):
            alternatives = _ingredient_items(ingredient)
            for name in alternatives:
                available = max(0, state.count(name) - materials.get(name, 0))
                take = min(count, available)
                if take:
                    materials[name] = materials.get(name, 0) + take
                    count -= take
                if not count:
                    break
            if count and ingredient == "#planks":
                for log in ALL_LOG_BLOCKS:
                    take = min(state.count(log), (count + 3) // 4)
                    if take:
                        materials[log] = take
                        count = max(0, count - take * 4)
                    if not count:
                        break
            if count:
                name = alternatives[0]
                materials[name] = materials.get(name, 0) + count
        return tuple((name, qty, "consume") for name, qty in materials.items())

    def run(self, ex, state):
        item = self.args["item"]
        st = state.refresh_status(ex.client, max_age_s=0)
        shelter = shelter_at_stance(state, st)
        indoor = shelter is not None
        if indoor and not state.count(item) and not shelter_crafting_allowed(state, st, shelter):
            raise Replan("避难所当前不适合继续制作铁器")
        if not state.count(item) and _affordable(item, state):
            plank_qty = next((qty for ingredient, qty in _gear_ingredients(item, state) if ingredient == "#planks"), 0)
            while sum(state.count(p) for p in _PLANK_ITEMS) < plank_qty:
                log = next((l for l in ALL_LOG_BLOCKS if state.count(l)), None)
                if log is None:
                    break
                plank = log.removesuffix("_log") + "_planks"
                yield from craft_recipe(ex, state, plank, goal_qty=state.count(plank) + 4, shelter_only=indoor)
            if item == "iron_pickaxe" and state.count("stick") < 2:
                yield from craft_recipe(ex, state, "stick", goal_qty=2, shelter_only=indoor)
        ready_pos = None
        if not indoor and RECIPES[item].requires_table:
            state.invalidate_inventory()
            inventory = state.refresh_inventory(ex.client)
            if not state.count(item) and has_craft_materials(item, craft_bag_counts(state, inventory)):
                check_craft_window_backoff(state, item)
                ready_pos = yield from ensure_crafting_table_ready(
                    ex, state, reserve_planks=(6 if item == "shield" else 0),
                )
                if ready_pos is None:
                    raise crafting_table_unavailable()
        crafted = yield from craft_recipe(ex, state, item, goal_qty=1, shelter_only=indoor, table_pos=ready_pos)
        if isinstance(crafted, dict) and int(crafted.get("gained", 0) or 0) > 0:
            slot = armor_equip_slot_for(item)
            if slot is not None and state.count(item) >= 1:
                try:
                    yield rec("equip", ex.equip(item, slot), item=item, slot=slot)
                    state.refresh_inventory(ex.client)
                except Replan:
                    pass

    def verify_done(self, state, before_counts):
        item = self.args["item"]
        return "" if state.count(item) >= 1 else f"背包未确认指定铁器 {item}"
