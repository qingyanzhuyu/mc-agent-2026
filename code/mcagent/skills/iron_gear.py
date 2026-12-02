"""Craft exact iron equipment using the shared vanilla recipe table."""
from __future__ import annotations

from dataclasses import replace

from ..cardhit import card_hit
from ..runtime import Replan
from .base import Param, Skill, rec
from .camp_plan import armor_equip_slot_for
from .mine_return import ensure_crafting_table_ready
from .night_shelter import shelter_at_stance, shelter_static_allowed
from .recipes import (
    RECIPES,
    _ingredient_items,
    check_craft_window_backoff,
    craft_bag_counts,
    craft_recipe,
    craft_table_cooling,
    craft_window_backoff_reason,
    crafting_table_unavailable,
    has_craft_materials,
)
from .registry import register
from .sightline import eye_to_block_dist
from .world_memo import ALL_LOG_BLOCKS, memo_for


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


def _known_nearby_table(state, st, shelter) -> bool:
    if shelter is not None:
        table = shelter.get("work_stations", {}).get("crafting_table")
        return table is not None and not craft_table_cooling(state, table)
    dim = state.world_scope()[0]
    memo = memo_for(state)
    try:
        return any(
            eye_to_block_dist(st, pos) <= 16.0
            and not memo.is_blocked(pos, dimension=dim, category="station")
            for pos in memo.stations("crafting_table", dimension=dim)
        )
    except Replan:  # No valid player position to establish proximity.
        return False


def _iron_gear_backoff(state, item, st, shelter) -> str:
    """Only gate recipes the requested gear still needs."""
    if reason := craft_window_backoff_reason(state, item):
        return reason
    recipe = RECIPES[item]
    if reason := craft_window_backoff_reason(state, "oak_planks"):
        for ingredient, qty in recipe.ingredients:
            if ingredient == "#planks" and sum(state.count(p) for p in _PLANK_ITEMS) < qty:
                return reason
    if item == "iron_pickaxe" and state.count("stick") < 2:
        if reason := craft_window_backoff_reason(state, "stick"):
            return reason
    if (recipe.requires_table and (reason := craft_window_backoff_reason(state, "crafting_table"))
            and not state.count("crafting_table") and not _known_nearby_table(state, st, shelter)):
        return reason
    return ""


@register
class CraftIronGear(Skill):
    name = "craft_iron_gear"
    description = "按配方核对铁料并制造指定装备、桶、盾或工具"
    params = {"item": Param(str, "指定成品", choices=_GEAR)}
    goal = "acq:{item}"
    cooldown_s = 30.0  # Preserve the ordinary failure cooldown alongside the window gate.
    verified = "live"
    _OWNED_REASON = "已持有成品"
    _MATERIAL_REASON = "没有未持有且材料备齐的铁器"

    @classmethod
    def blocked(cls, state) -> str:
        return cls._item_availability(state, first_only=True)[0]

    @classmethod
    def menu_entry(cls, state) -> tuple[str, dict[str, Param]]:
        reason, available = cls._item_availability(state)
        if reason:
            return reason, {}
        item = cls.params["item"]
        if available == item.choices:
            return "", cls.params
        card_hit("C-403", "铁器可启动菜单仅展示可合成且未持有的成品")
        return "", {"item": replace(item, choices=available)}

    @classmethod
    def _item_availability(cls, state, *, first_only: bool = False) -> tuple[str, tuple[str, ...]]:
        st = state.snapshot()
        shelter = shelter_at_stance(state, st)
        if shelter is not None and not shelter_static_allowed(state, st, shelter):
            return "避难所当前不适合继续制作铁器", ()
        available = []
        owned = False
        backoff = ""
        for item in cls.params["item"].choices:
            reason = cls._item_blocker(state, item, st, shelter)
            if not reason:
                if first_only:
                    return "", (item,)
                available.append(item)
            elif reason == cls._OWNED_REASON:
                owned = True
            elif reason != cls._MATERIAL_REASON:
                backoff = backoff or reason
        if available:
            return "", tuple(available)
        if owned:
            card_hit("C-403", "已有铁器但没有可启动的新配方，阻止整项放行")
        if backoff:
            card_hit("C-382", "可制作的铁器均在合成窗口退避，不进入可启动菜单")
            return backoff, ()
        return cls._MATERIAL_REASON, ()

    @classmethod
    def _item_blocker(cls, state, item, st, shelter) -> str:
        if state.count(item):
            return cls._OWNED_REASON
        if not _can_craft(item, state, shelter):
            return cls._MATERIAL_REASON
        return _iron_gear_backoff(state, item, st, shelter)

    def can_start(self, state):
        item = self.args["item"]
        st = state.snapshot()
        shelter = shelter_at_stance(state, st)
        if shelter is not None and not shelter_static_allowed(state, st, shelter):
            return False
        reason = self._item_blocker(state, item, st, shelter)
        if reason == self._OWNED_REASON:
            card_hit("C-403", "阻止派发已持有成品的铁器配方")
        elif reason and reason != self._MATERIAL_REASON:
            card_hit("C-382", f"铁器 {item} 所需合成窗口正在退避，阻止派发")
        return not reason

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
        if indoor and not state.count(item) and not shelter_static_allowed(state, st, shelter):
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
