"""Craft exact iron and copper equipment using the shared vanilla recipes."""
from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan, State
from .base import Param, Skill, rec
from .camp_plan import armor_equip_slot_for, empty_slot_count, is_near_camp
from .declutter import select_junk
from .diamond import _already_has_gear
from .field import _slot_item, equip_item
from .items import AIR, PLACEABLE_BLOCKS, bare
from .mine_return import (
    ensure_crafting_table_ready, is_in_known_mine, is_underground_in_mine, return_to_surface_from_mine,
)
from .mining_terrain import mining_name
from .night_shelter import (
    hostile_clear, is_night_shelter_window, safe_for_night_work, safe_for_shelter_work, shelter_at_stance,
    shelter_static_allowed,
    worksite_hostile_on_other_layer,
)
from .observations import refresh_inventory
from .pick_budget import (
    IRON_PICK_INGOTS, bucket_kit_priority, iron_pick_count, iron_pick_replacement_due,
    iron_pick_replacement_urgent, iron_pick_reserve, permits_iron_pick_replacement,
)
from .recipes import (
    RECIPES,
    EmptyCraftReceipt,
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
from .shelter_work import mark_shelter_craft_path_blocked, require_shelter_worksite, shelter_crafting_table
from .sightline import TEMP_STATION_REACH, block_cell, can_reach_block, eye_to_block_dist
from .workstations import MineTableUnavailable, TEMP_STATION_PASSABLE, TempStationUnavailable, temp_station
from .world_memo import ALL_LOG_BLOCKS, memo_for


_GEAR = (
    "iron_pickaxe", "iron_boots", "iron_helmet", "iron_chestplate", "iron_leggings",
    "bucket", "shield", "iron_sword", "flint_and_steel", "shears", "compass", "fishing_rod",
)
IRON_ARMOR = ("iron_chestplate", "iron_leggings", "iron_helmet", "iron_boots")
IRON_ARMOR_REINFORCEMENT = ("iron_chestplate", "iron_helmet", "iron_leggings")
_IRON_ARMOR_COST = {item: dict(RECIPES[item].ingredients)["iron_ingot"] for item in IRON_ARMOR_REINFORCEMENT}
_IRON_ARMOR_MATERIALS = ("iron", "diamond", "netherite")
_COPPER_AUTO_GEAR = ("copper_pickaxe", "copper_chestplate", "copper_helmet", "copper_boots")
_COPPER_GEAR = (*_COPPER_AUTO_GEAR, "copper_axe", "copper_leggings")
_STICK_TOOLS = frozenset({"iron_pickaxe", "copper_pickaxe", "copper_axe"})
_COPPER_CRAFT_PAUSE_S = 30.0
_COPPER_CRAFT_PAUSES: WeakKeyDictionary[State, tuple[tuple[str, int, int], float]] = WeakKeyDictionary()
_DISCARDABLE_RUBBLE = frozenset({"andesite", "diorite", "granite", "tuff", "dirt", "cobblestone"})
_KEEP_BUILDING_BLOCKS = 32
_BUILDING_BLOCKS = frozenset(name for name in PLACEABLE_BLOCKS if not name.endswith("_planks"))
_FURNACE_STONE = frozenset(_ingredient_items(RECIPES["furnace"].ingredients[0][0]))
_FURNACE_STONE_COST = RECIPES["furnace"].ingredients[0][1]
_PLAIN_STACK_FIELDS = frozenset({"name", "count", "slot"})
_PLANK_ITEMS = tuple(item for item in RECIPES if item.endswith("_planks"))


def _gear_ingredients(item, state):
    for ingredient, qty in RECIPES[item].ingredients:
        if item in _STICK_TOOLS and ingredient == "stick" and state.count("stick") < qty:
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


EARLY_IRON_GEAR = ("bucket", "shield", "iron_helmet")


def next_early_iron_gear(state) -> str | None:
    """Return the first missing upgrade, even when its recipe is not yet funded."""
    if bucket_kit_priority(state):
        return "bucket"
    if not state.count("shield"):
        return "shield"
    if not (state.count("iron_helmet") or _already_has_gear("diamond_helmet", state)):
        return "iron_helmet"
    return None


def _has_gear(item, state) -> bool:
    if item == "iron_pickaxe":
        return not iron_pick_replacement_due(state)
    return state.count(item) > 0 and not (item == "bucket" and bucket_kit_priority(state))


FIRST_IRON_HELMET_INGOTS = _IRON_ARMOR_COST["iron_helmet"]
FIRST_IRON_BOOTS_INGOTS = dict(RECIPES["iron_boots"].ingredients)["iron_ingot"]
_OBTAIN_ARMOR = "minecraft:story/obtain_armor"
_IRON_TOOLS = "minecraft:story/iron_tools"


def iron_pick_lost(state, completed_advs=()) -> bool:
    return (not state.inventory_dirty and not iron_pick_count(state)
            and (_IRON_TOOLS in completed_advs or _IRON_TOOLS in state.completed_advancements))


def _first_armor_missing(state, completed_advs=()):
    return (not state.inventory_dirty and _OBTAIN_ARMOR not in completed_advs
            and _OBTAIN_ARMOR not in state.completed_advancements
            and not any(state.count(piece) for piece in IRON_ARMOR))


def first_iron_helmet_due(state, completed_advs=()) -> bool:
    return (state.count("iron_pickaxe") > 0 and bool(iron_pick_count(state))
            and not state.count("diamond_pickaxe") and _first_armor_missing(state, completed_advs))


def opening_iron_armor(state, completed_advs=()) -> tuple[str, int] | None:
    """Choose the first scoring recipe and the total stock required to fund it."""
    from .iron import carried_iron_input_count

    if not _first_armor_missing(state, completed_advs):
        return None
    held_pick = iron_pick_count(state)
    if iron_pick_lost(state, completed_advs) or (held_pick and not first_iron_helmet_due(state, completed_advs)):
        return None
    if not held_pick:
        stock = state.count("iron_ingot") + carried_iron_input_count(state)
        if stock >= FIRST_IRON_BOOTS_INGOTS and not first_pick_and_armor_funded(state, FIRST_IRON_BOOTS_INGOTS):
            return "iron_boots", FIRST_IRON_BOOTS_INGOTS
        return None
    return "iron_helmet", FIRST_IRON_HELMET_INGOTS + iron_pick_reserve(state, "iron_ingot")


def first_pick_and_armor_funded(state, armor_ingots: int) -> bool:
    return (not iron_pick_count(state) and state.count("iron_ingot") >= armor_ingots + IRON_PICK_INGOTS
            and _affordable("iron_pickaxe", state))


def iron_gear_protection_allowed(state, item) -> bool:
    """Protect urgent pick iron and the first scoring armor; buckets precede later upgrades."""
    if item not in IRON_ARMOR and item not in ("shield", "iron_sword"):
        return True
    if item in IRON_ARMOR and iron_pick_lost(state):
        return False
    if (item == "iron_boots" and _first_armor_missing(state)
            and first_pick_and_armor_funded(state, FIRST_IRON_BOOTS_INGOTS)):
        return False  # The first pick is immediately craftable without giving up the boots.
    if (item in ("iron_boots", "iron_helmet") and (plan := opening_iron_armor(state)) is not None
            and item == plan[0] and state.count("iron_ingot") >= plan[1]):
        return True
    if item in IRON_ARMOR and iron_pick_reserve(state, "iron_ingot") > 0:
        cost = FIRST_IRON_BOOTS_INGOTS if item == "iron_boots" else _IRON_ARMOR_COST[item]
        if state.count("iron_ingot") < cost + IRON_PICK_INGOTS:
            return False
    if (item == "shield" and state.count("iron_pickaxe") and any(state.count(piece) for piece in IRON_ARMOR)
            and state.count("iron_ingot") > iron_pick_reserve(state, "iron_ingot")
            and "minecraft:story/deflect_arrow" not in state.completed_advancements):
        return True
    if bucket_kit_priority(state):
        if not state.count(item) and _affordable(item, state):
            card_hit("C-1084", f"留铁做桶跳过 {item}")
        return False
    return item == "shield" or iron_pick_replacement_urgent(state) or bool(state.count("shield"))


def _can_craft(item, state, shelter):
    if shelter and shelter.get("craft_worksite_blocked") and RECIPES[item].requires_table:
        return False
    if not _affordable(item, state):
        return False
    if (shelter is None or not RECIPES[item].requires_table or state.count("crafting_table")
            or "crafting_table" in shelter.get("work_stations", {})):
        return True
    plank_cost = sum(qty for ingredient, qty in _gear_ingredients(item, state) if ingredient == "#planks")
    wood = sum(state.count(p) for p in _PLANK_ITEMS) + 4 * sum(state.count(log) for log in ALL_LOG_BLOCKS)
    return wood >= plank_cost + 4


def _known_nearby_table(state, st, shelter, *, reach=16.0) -> bool:
    if shelter is not None:
        table = shelter.get("work_stations", {}).get("crafting_table")
        return table is not None and not craft_table_cooling(state, table)
    dim = state.world_scope()[0]
    memo = memo_for(state)
    try:
        return any(
            eye_to_block_dist(st, pos) <= reach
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


def iron_armor_slot_protected(state, item) -> bool:
    suffix = item.removeprefix("iron_")
    worn = _slot_name(state, armor_equip_slot_for(item))
    material, _, worn_suffix = worn.partition("_")
    return worn_suffix == suffix and material in _IRON_ARMOR_MATERIALS


def _iron_armor_funded(state, item) -> bool:
    return (state.count("iron_ingot") >= _IRON_ARMOR_COST[item] + iron_pick_reserve(state, "iron_ingot")
            and iron_gear_protection_allowed(state, item))


def next_iron_armor(state) -> str | None:
    """First affordable upgrade in chest/head/legs order under the current iron budget."""
    if state.inventory_dirty:
        return None
    for item in IRON_ARMOR_REINFORCEMENT:
        if (not iron_armor_slot_protected(state, item)
                and not _already_has_gear(item.replace("iron_", "diamond_", 1), state)
                and (state.count(item) or _iron_armor_funded(state, item))):
            return item
    return None

def next_rebuild_armor(state) -> str | None:
    if state.inventory_dirty:
        return None
    return next((item for item in IRON_ARMOR[:2] if not iron_armor_slot_protected(state, item)), None)


def _rebuild_armor_funded(state, item) -> bool:
    return (not iron_pick_lost(state)
            and state.count("iron_ingot") >= _IRON_ARMOR_COST[item] + iron_pick_reserve(state, "iron_ingot"))



def _reinforcement_work_safe(state, st, shelter) -> bool:
    if not st.get("pos") or st.get("on_ground") is not True:
        return False
    if shelter is not None:
        return shelter_static_allowed(state, st, shelter)
    return safe_for_night_work(state, st, clear_dist=12.0, min_hp=12.0)


def _prepare_ingredients(ex, state, item, *, indoor, check=None, allow_slot_clear=True):
    plank_qty = next((qty for ingredient, qty in _gear_ingredients(item, state) if ingredient == "#planks"), 0)
    while sum(state.count(p) for p in _PLANK_ITEMS) < plank_qty:
        log = next((name for name in ALL_LOG_BLOCKS if state.count(name)), None)
        if log is None:
            break
        plank = log.removesuffix("_log") + "_planks"
        yield from craft_recipe(
            ex, state, plank, goal_qty=state.count(plank) + 4, shelter_only=indoor,
            allow_slot_clear=allow_slot_clear, check_request=check,
        )
    if item in _STICK_TOOLS and state.count("stick") < 2:
        yield from craft_recipe(
            ex, state, "stick", goal_qty=2, shelter_only=indoor,
            allow_slot_clear=allow_slot_clear, check_request=check,
        )


class _ExactGear(Skill):
    goal = "acq:{item}"

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        item = args["item"]
        if _has_gear(item, state):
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


@register
class CraftIronGear(_ExactGear):
    name = "craft_iron_gear"
    description = "按配方核对铁料并制造指定装备、桶、盾或工具"
    params = {
        "item": Param(str, "指定成品", choices=_GEAR),
        "reinforce": Param(bool, "按当前铁料预算补甲并穿戴", default=False, internal=True),
    }
    cooldown_s = 30.0  # Preserve the ordinary failure cooldown alongside the window gate.
    verified = "live"
    _OWNED_REASON = "已持有成品"
    _MATERIAL_REASON = "没有未持有且材料备齐的铁器"
    _rebuild = False

    @classmethod
    def for_rebuild(cls, **args):
        skill = cls(**args)
        skill._rebuild = True
        return skill

    @classmethod
    def blocked(cls, state) -> str:
        item = next_iron_armor(state)
        if item is not None and state.count(item):
            return ""  # The reinforcement step may only need to equip a carried piece.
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
        if item == "iron_pickaxe" and not permits_iron_pick_replacement(state):
            return cls._OWNED_REASON
        if _has_gear(item, state):
            return cls._OWNED_REASON
        if not _can_craft(item, state, shelter) or not iron_gear_protection_allowed(state, item):
            return cls._MATERIAL_REASON
        return _iron_gear_backoff(state, item, st, shelter)

    def can_start(self, state):
        item = self.args["item"]
        st = state.snapshot()
        shelter = shelter_at_stance(state, st)
        if self._rebuild:
            return (item == next_rebuild_armor(state) and _reinforcement_work_safe(state, st, shelter)
                    and (state.count(item) or (_rebuild_armor_funded(state, item)
                         and _can_craft(item, state, shelter) and not _iron_gear_backoff(state, item, st, shelter))))
        if self.args["reinforce"]:
            if item != next_iron_armor(state) or not _reinforcement_work_safe(state, st, shelter):
                return False
            if state.count(item):
                return True
        if shelter is not None and not shelter_static_allowed(state, st, shelter):
            return False
        reason = self._item_blocker(state, item, st, shelter)
        if reason == self._OWNED_REASON:
            card_hit("C-403", "阻止派发已持有成品的铁器配方")
        elif reason and reason != self._MATERIAL_REASON:
            card_hit("C-382", f"铁器 {item} 所需合成窗口正在退避，阻止派发")
        return not reason

    def run(self, ex, state):
        item = self.args["item"]
        st = state.refresh_status(ex.client, max_age_s=0)
        shelter = shelter_at_stance(state, st)
        indoor = shelter is not None
        rebuild = self._rebuild
        reinforce = self.args["reinforce"]
        scope, connection, epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch
        if reinforce:
            state.refresh_inventory(ex.client)
            wanted = next_rebuild_armor(state) if rebuild else next_iron_armor(state)
            if item != wanted or not _reinforcement_work_safe(state, st, shelter):
                raise Replan("补甲条件已变化，须确认铁料预算和安全站位")
            if state.count(item):
                if indoor:
                    require_shelter_worksite(ex, state)
                yield from equip_item(ex, state, item, armor_equip_slot_for(item))
                card_hit("C-971", f"穿回背包中已有的 {item}")
                return
        if item in ("iron_pickaxe", "bucket", "shield", "iron_sword") or item in IRON_ARMOR:
            state.refresh_inventory(ex.client)
        needs_gear = not _has_gear(item, state)
        if item == "iron_pickaxe" and not needs_gear:
            return

        def check_pick_recovery():
            if iron_pick_lost(state):
                card_hit("C-1343", "原 C-1298：已取得的铁镐丢失，停止制甲并优先补镐")
                raise Replan("已取得的铁镐丢失，须先补回铁镐再制甲")
            if not rebuild and not iron_gear_protection_allowed(state, item):
                raise Replan("现场铁料不再满足制甲及补镐预算")

        if needs_gear and item in IRON_ARMOR:
            check_pick_recovery()
        if needs_gear and not rebuild and not iron_gear_protection_allowed(state, item):
            raise Replan("铁料先用于桶和盾牌")
        if indoor and needs_gear and not shelter_static_allowed(state, st, shelter):
            raise Replan("避难所当前不适合继续制作铁器")
        first_armor = needs_gear and item in IRON_ARMOR and _first_armor_missing(state)
        first_helmet = first_armor and item == "iron_helmet" and first_iron_helmet_due(state)
        if needs_gear and _affordable(item, state):
            yield from _prepare_ingredients(ex, state, item, indoor=indoor)
        goal_qty = 1
        if item == "bucket" and needs_gear:
            goal_qty += state.count("bucket")
        if item == "iron_pickaxe" and not _has_gear(item, state):
            goal_qty += state.count(item)
            if goal_qty > 1:
                card_hit("C-226", "库存铁镐耐久不足，按净增一把补造")

        def craft_at(table=None):
            return (yield from craft_recipe(
                ex, state, item, goal_qty=goal_qty, shelter_only=indoor, table_pos=table,
                check_request=check_reinforcement if reinforce else check_pick_recovery if item in IRON_ARMOR else None,
            ))

        def check_setup(status):
            if (state.world_scope() != scope or state.connection_epoch != connection or ex._preempt_epoch != epoch
                    or not _reinforcement_work_safe(state, status, shelter)):
                raise Replan("补甲站位已不安全")

        def check_reinforcement():
            check_setup(state.snapshot())
            funded = _rebuild_armor_funded if rebuild else _iron_armor_funded
            if not funded(state, item):
                raise Replan("补甲不再满足当前铁料预算")

        try:
            state.invalidate_inventory()
            inventory = state.refresh_inventory(ex.client)
            if indoor and reinforce and needs_gear:
                st, _ = require_shelter_worksite(ex, state)
                check_reinforcement()
                check_craft_window_backoff(state, item)
                table = shelter_crafting_table(ex, state, st)
                if table is None:
                    def check_indoor_setup():
                        now, _ = require_shelter_worksite(ex, state)
                        check_setup(now)

                    # Reclaim needs the stance check, not the pre-craft ingot budget.
                    crafted = yield from temp_station(
                        ex, state, st, work=craft_at, reuse=False, check=check_indoor_setup,
                    )
                else:
                    crafted = yield from craft_at(table)
            elif (not indoor and needs_gear and RECIPES[item].requires_table
                  and has_craft_materials(item, craft_bag_counts(state, inventory))):
                check_craft_window_backoff(state, item)

                def check_field_setup():
                    check_setup(state.refresh_status(ex.client, max_age_s=0))

                reserve_planks = 6 if item == "shield" else 0
                try:
                    crafted = yield from temp_station(
                        ex, state, state.st, work=craft_at, reserve_planks=reserve_planks,
                        check=check_field_setup if reinforce else None,
                    )
                except TempStationUnavailable as exc:
                    if exc.nearby_hostile or isinstance(exc, MineTableUnavailable):
                        raise
                    # An intact night seal exits via NightShelter. Once unsealed, a
                    # portable table with no safe local site can be used at the verified exit.
                    if not reinforce and not exc.missing_supplies and is_underground_in_mine(ex, state):
                        if not (yield from return_to_surface_from_mine(ex, state)):
                            raise MineTableUnavailable("矿道内无法放台，也未确认安全返表") from exc
                        st = state.refresh_status(ex.client, max_age_s=0)
                        if state.world_scope() != scope or state.connection_epoch != connection or ex._preempt_epoch != epoch:
                            raise Replan("铁器返表途中被抢占或会话变化")
                        card_hit("C-1337", "矿道无法就地放台，沿已核验退路返表后重新准备工作台")
                        crafted = yield from temp_station(
                            ex, state, st, work=craft_at, reserve_planks=reserve_planks, extend=True,
                        )
                    else:
                        table = yield from ensure_crafting_table_ready(
                            ex, state, existing_only=True, local_only=reinforce,
                            check_local_setup=check_setup if reinforce else None,
                        )
                        if table is None:
                            if exc.missing_supplies:
                                if item != "iron_pickaxe":
                                    card_hit("C-1196", f"{item} 缺造台材料，挂起但允许原地补木解封")
                                raise crafting_table_unavailable(supplies_can_wake=True) from exc
                            raise
                        crafted = yield from craft_at(table)
            else:
                crafted = yield from craft_at()
            if reinforce:
                check_setup(state.refresh_status(ex.client, max_age_s=0))
                yield from equip_item(ex, state, item, armor_equip_slot_for(item))
                if rebuild:
                    card_hit("C-1170", f"核心重装已制作并穿戴 {item}")
                card_hit("C-971", f"按当前铁料预算制作并已穿上 {item}")
        except Replan as exc:
            if RECIPES[item].requires_table:
                mark_shelter_craft_path_blocked(ex, state, shelter, exc, item=item)
            raise
        if not reinforce and isinstance(crafted, dict) and int(crafted.get("gained", 0) or 0) > 0:
            if first_armor:
                card_hit("C-1343", f"原 C-1298：按现有铁料和补镐预算确认首件铁甲 {item}")
            if first_helmet:
                card_hit("C-1234", "首镐后用下一批铁锭制作首件铁甲，保留紧急补镐预算")
            slot = armor_equip_slot_for(item)
            if slot is not None and state.count(item) >= 1:
                try:
                    yield rec("equip", ex.equip(item, slot), item=item, slot=slot)
                    state.refresh_inventory(ex.client)
                except Replan:
                    pass

    def verify_done(self, state, before_counts):
        item = self.args["item"]
        if self.args["reinforce"]:
            return "" if iron_armor_slot_protected(state, item) else f"未确认穿戴 {item}"
        return "" if state.count(item) >= 1 else f"背包未确认指定铁器 {item}"


def copper_work_safe(state: State, st: Mapping[str, Any], *, local_table: bool = False, client=None) -> bool:
    if (not st.get("pos") or st.get("on_ground") is not True or state.in_safe_mode
            or st.get("ready") is False or st.get("alive") is False
            or any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
            or state.get_recent_hurt(max_age_s=3.0)):
        return False
    if (shelter := shelter_at_stance(state, st)) is not None:
        return shelter_static_allowed(state, st, shelter) and safe_for_shelter_work(state, st)
    if hostile_clear(st, 12):
        return True
    if hostile_clear(st, 8):
        return ((local_table and not is_night_shelter_window(st))
                or is_near_camp(state, max_dist=6)
                or (state.world_scope()[0] == "overworld" and is_in_known_mine(state, st["pos"])))
    if (is_in_known_mine(state, st["pos"], require_record=True)
            and worksite_hostile_on_other_layer(state, st, clear_dist=8, client=client)):
        card_hit("C-588", "已知矿道铜作业放行高差至少四格的近敌")
        return True
    return False


def has_outgrown_copper(state: State) -> bool:
    return bool(iron_pick_count(state) or any(state.count(piece) for piece in IRON_ARMOR))


def _copper_pick_needed(state):
    return not any(state.count(item) for item in (
        "copper_pickaxe", "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
    ))


def _armor_slot_empty(state, slot):
    armor = state.inventory.get("armor")
    if not isinstance(armor, Mapping):
        return False
    keys = ("torso", "chest") if slot == "torso" else (slot,)
    present = [armor[key] for key in keys if key in armor]
    return bool(present) and all(
        entry is None or (isinstance(entry, Mapping) and bare(entry.get("name")) in AIR)
        for entry in present
    )


def copper_ingot_demand(state: State) -> int:
    """Total ingot cost of missing auto gear (at most 20), not net of carried ingots."""
    return sum(
        qty
        for item in _COPPER_AUTO_GEAR
        if (_copper_pick_needed(state) if item == "copper_pickaxe"
            else not state.count(item) and _armor_slot_empty(state, armor_equip_slot_for(item)))
        for name, qty in RECIPES[item].ingredients if name == "copper_ingot"
    )


def _in_bag(state, item):
    return any(isinstance(stack, dict) and bare(stack.get("name")) == item and stack.get("count", 0) > 0
               for stack in state.inventory.get("items") or ())


def _slot_name(state, slot):
    if slot not in ("hand", "off-hand") and not isinstance(state.inventory.get("armor"), Mapping):
        return ""
    entry = _slot_item(state.inventory, slot)
    return bare(entry.get("name")) if isinstance(entry, Mapping) else ""


def _copper_backoff_reason(item, state):
    if reason := craft_window_backoff_reason(state, item):
        return reason
    if item in _STICK_TOOLS and state.count("stick") < 2:
        # Planks and sticks both use the 2×2 inventory window.
        return craft_window_backoff_reason(state, "stick")
    return ""


def _disposable_stack(state: State) -> tuple[str, int] | None:
    """Narrow declutter's excess to one plain stack above all reserves."""
    from ..loop.reserve import reserved_item_counts

    stacks = state.inventory.get("items")
    if not isinstance(stacks, list):
        return None
    junk = {name: qty for name, qty in select_junk(state)
            if name.endswith("_leaves") or name == "leaf_litter" or name in _DISCARDABLE_RUBBLE}
    if not junk:
        return None
    building = Counter()
    sizes_by_name: dict[str, list[int]] = {}
    unverified = set()
    seen_slots = set()
    for stack in stacks:
        if not isinstance(stack, Mapping) or not isinstance(stack.get("name"), str) or not stack["name"]:
            return None  # An unidentified row could be a second stack of the same item.
        name = bare(stack["name"])
        slot, qty = stack.get("slot"), stack.get("count")
        if type(slot) is not int or slot < 0:
            unverified.add(name)
            continue
        if slot in seen_slots:
            return None
        seen_slots.add(slot)
        if type(qty) is not int or not 1 <= qty <= 64:
            unverified.add(name)
            continue
        if name in _BUILDING_BLOCKS or name in _FURNACE_STONE:
            building[name] += qty
        if name in junk:
            if stack.keys() <= _PLAIN_STACK_FIELDS:
                sizes_by_name.setdefault(name, []).append(qty)
            else:
                unverified.add(name)
    if not sizes_by_name:
        return None
    reserved = reserved_item_counts(state)
    equipped = {_slot_name(state, "hand"), _slot_name(state, "off-hand")}
    available = {name: max(0, qty - reserved.get(name, 0)) for name, qty in building.items()}
    build_stock = sum(available.get(name, 0) for name in _BUILDING_BLOCKS)
    furnace_stone = sum(available.get(name, 0) for name in _FURNACE_STONE)
    chosen = None
    for name, sizes in sizes_by_name.items():
        if name in unverified or name in equipped or reserved.get(name):
            continue
        sizes.sort()
        count = sizes[-1]
        # §4.13 addresses the item name, not a slot. The largest stack count
        # clears at least one, but must not clear two.
        if count > junk[name] or (len(sizes) > 1 and count >= sizes[0] + sizes[1]):
            continue
        if name in _BUILDING_BLOCKS and build_stock - count < _KEEP_BUILDING_BLOCKS:
            continue
        if name in _FURNACE_STONE and furnace_stone - count < _FURNACE_STONE_COST:
            continue
        candidate = count, name
        if chosen is None or candidate < chosen:
            chosen = candidate
    return (chosen[1], chosen[0]) if chosen is not None else None


def _can_afford_copper_table(item, state) -> bool:
    # Use the same total and single-species checks as temp_station, including
    # planks that will be spent making sticks before the table is placed.
    reserve = sum(qty for ingredient, qty in _gear_ingredients(item, state) if ingredient == "#planks")
    _, table_cost = RECIPES["crafting_table"].ingredients[0]
    total = largest = 0
    for plank in _PLANK_ITEMS:
        recipe = RECIPES[plank]
        inputs, cost = recipe.ingredients[0]
        stock = state.count(plank) + recipe.output * (sum(state.count(n) for n in _ingredient_items(inputs)) // cost)
        total += stock
        largest = max(largest, stock)
        if total >= table_cost + reserve and largest >= table_cost:
            return True
    return False


def _copper_recipe_ready(item, state, st, *, check_space=True, table_ready=False):
    if has_outgrown_copper(state):
        if state.count(item) or state.count("copper_ingot") >= dict(RECIPES[item].ingredients)["copper_ingot"]:
            card_hit("C-473", "已有铁镐或铁甲，跳过铜器合成与换装")
        return False
    slot = armor_equip_slot_for(item)
    if slot is not None and not _armor_slot_empty(state, slot):
        return False
    if state.count(item):
        return _in_bag(state, item) and (slot is not None or _slot_name(state, "hand") != item)
    if _copper_backoff_reason(item, state):
        return False
    pause = _COPPER_CRAFT_PAUSES.get(state)
    if pause is not None and pause[0] == state.world_scope() and time.monotonic() < pause[1]:
        return False
    if item == "copper_pickaxe" and not _copper_pick_needed(state):
        return False
    if not _affordable(item, state):
        return False
    if RECIPES[item].requires_table:
        shelter = shelter_at_stance(state, st)
        if shelter and shelter.get("craft_worksite_blocked"):
            return False
        if (not table_ready and not state.count("crafting_table")
                and not _can_afford_copper_table(item, state)
                and not _known_nearby_table(state, st, shelter, reach=TEMP_STATION_REACH)):
            card_hit("C-1165", f"{item} 缺可用工作台及预留木棍料后的造台木板，跳过派发")
            return False
    if not check_space:
        return True
    slots = empty_slot_count(state)
    return bool(slots) or (slots == 0 and (
        (state.count("crafting_table") == 1 and _in_bag(state, "crafting_table"))
        or _disposable_stack(state) is not None
    ))


def copper_gear_candidates(
    state: State, st: Mapping[str, Any],
) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield eligible automatic gear in pick, chest, helmet, boots order."""
    if state.inventory_dirty or not copper_work_safe(state, st):
        return
    for item in _COPPER_AUTO_GEAR:
        if armor_equip_slot_for(item) is None and state.count(item):
            # /dig selects tools from the bag (API v1.3.27 §4.2); skip equip-only work.
            if _copper_recipe_ready(item, state, st):
                card_hit("C-504", f"跳过 {item} 的自动主手换装")
            continue
        if _copper_recipe_ready(item, state, st):
            yield CraftCopperGear.name, {"item": item}


def _confirm_empty_receipt(ex, state, item, slot, receipt, *, scope, stance, slots, epoch):
    consumed = receipt.reported_consumed.copy()
    for poll in range(6):
        if poll:
            time.sleep(0.05)
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or not copper_work_safe(state, st, local_table=True, client=ex.client)
                or math.dist(st["pos"], stance) > 0.5):
            break
        refresh_inventory(ex, state)
        if state.world_scope() != scope or state.inventory_dirty:
            break
        if _in_bag(state, item) or _slot_name(state, slot) == item:
            return
        for name, qty in receipt.observed_consumed(state).items():
            consumed[name] = max(consumed.get(name, 0), qty)
    detail = (f"{item} 回执 gained=0，未确认入包或装备；"
              f"扣料={consumed}，空位={slots}→{empty_slot_count(state)}")
    if consumed and state.world_scope() == scope:
        _COPPER_CRAFT_PAUSES[state] = (scope, time.monotonic() + _COPPER_CRAFT_PAUSE_S)
        card_hit("C-048", f"暂停连造铜器：{detail}")
    raise Replan(detail) from receipt


def _verified_table(ex, st, pos):
    return (can_reach_block(ex, st, pos, reach=TEMP_STATION_REACH,
                            passable=TEMP_STATION_PASSABLE, reject_waterlogged=True)
            and mining_name(ex, pos, force=True) == "crafting_table")


@register
class CraftCopperGear(_ExactGear):
    name = "craft_copper_gear"
    description = "安全时合成并装备铜工具或空槽铜甲，不消耗铁锭"
    params = {"item": Param(str, "指定成品", choices=_COPPER_GEAR)}
    verified = "offline"

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        if not state.inventory_dirty and copper_work_safe(state, st):
            if any(_copper_recipe_ready(item, state, st) for item in _COPPER_GEAR):
                return ""
        return "位置不安全或没有可制作、穿戴的铜器"

    def can_start(self, state):
        st = state.snapshot()
        return (not state.inventory_dirty and copper_work_safe(state, st)
                and _copper_recipe_ready(self.args["item"], state, st))

    def _craft(self, ex, state, item, slot, st, scope, epoch):
        shelter = shelter_at_stance(state, st)
        indoor = shelter is not None
        discarded = False

        def active(now, *, local_table=False):
            return (state.world_scope() == scope and ex._preempt_epoch == epoch
                    and copper_work_safe(state, now, local_table=local_table, client=ex.client))

        def check_setup():
            now = require_shelter_worksite(ex, state)[0] if indoor else state.refresh_status(ex.client, max_age_s=0)
            if iron_pick_count(state):
                card_hit("C-1231", "铜器备台前复核到铁级镐，不再为铜器设置工位")
                raise Replan(f"已有铁级镐，不为 {item} 设置临时工作台")
            if not active(now, local_table=not indoor):
                card_hit("C-048", f"{item} 复核警戒后停止准备或使用工作台")
                raise Replan(f"当前位置已不适合准备工作台制作 {item}")

        def check_prep(table=None):
            now = state.refresh_status(ex.client, max_age_s=0)
            if (state.inventory_dirty or not active(now, local_table=table is not None)
                    or (table is not None and not _verified_table(ex, now, table))):
                raise Replan(f"当前位置已不适合准备 {item} 的材料")
            if reason := _copper_backoff_reason(item, state):
                raise Replan(reason)

        def ensure_slot(table=None):
            nonlocal discarded
            refresh_inventory(ex, state)
            now = state.refresh_status(ex.client, max_age_s=0)
            local_table = table is not None
            if (state.inventory_dirty or not active(now, local_table=local_table)
                    or (local_table and not _verified_table(ex, now, table))):
                raise Replan(f"当前位置已不适合为 {item} 腾背包空位")
            slots = empty_slot_count(state)
            if state.count(item) or slots:
                return
            if reason := _copper_backoff_reason(item, state):
                raise Replan(reason)
            if (slots != 0 or discarded
                    or not _copper_recipe_ready(item, state, now, check_space=False, table_ready=local_table)
                    or (stack := _disposable_stack(state)) is None):
                raise Replan(f"合成 {item} 前无法确认背包空位（empty_slots={slots}）")
            name, count = stack
            before = state.count(name)
            discarded = True
            receipt = ex.drop(name, count, stop_on=("hurt", "death"))
            yield rec("drop", receipt, item=name, count=count, reason="copper_gear_output_slot")
            refresh_inventory(ex, state)
            now = state.refresh_status(ex.client, max_age_s=0)
            if (state.inventory_dirty or not active(now, local_table=local_table)
                    or receipt.get("interrupted_by") or receipt.get("dimension_changed")
                    or (local_table and not _verified_table(ex, now, table))
                    or before - state.count(name) != count or not empty_slot_count(state)):
                raise Replan(f"丢弃 {name} 后未确认安全背包空位，暂停合成 {item}")
            card_hit("C-048", f"丢弃一格 {count} 个 {name}，为 {item} 确认空位")
            if not state.count(item) and not _copper_recipe_ready(
                item, state, now, check_space=False, table_ready=local_table,
            ):
                raise Replan(_copper_backoff_reason(item, state) or f"铜器合成前装备槽或材料已变化：{item}")

        preparing_sticks = item in _STICK_TOOLS and state.count("stick") < 2
        # A carried table may itself free a slot; do not discard before trying to place it.
        prep_after_table = preparing_sticks and empty_slot_count(state) == 0 and state.count("crafting_table")
        if preparing_sticks and not prep_after_table:
            if not empty_slot_count(state):
                yield from ensure_slot()
            if not state.count(item):
                yield from _prepare_ingredients(
                    ex, state, item, indoor=indoor, check=check_prep, allow_slot_clear=False,
                )

        def craft_at_table(ready_pos):
            refresh_inventory(ex, state)
            now = state.refresh_status(ex.client, max_age_s=0)
            if state.inventory_dirty or not active(now, local_table=True):
                raise Replan(f"当前位置已不适合制作 {item}")
            if _slot_name(state, slot) == item:
                return empty_slot_count(state)
            if not _copper_recipe_ready(item, state, now, check_space=False, table_ready=True):
                raise Replan(_copper_backoff_reason(item, state) or f"铜器合成前装备槽或材料已变化：{item}")
            if state.count(item):
                return empty_slot_count(state)
            if prep_after_table:
                yield from ensure_slot(ready_pos)
                if state.count(item):
                    return empty_slot_count(state)
                yield from _prepare_ingredients(
                    ex, state, item, indoor=indoor, check=lambda: check_prep(ready_pos), allow_slot_clear=False,
                )
                refresh_inventory(ex, state)
                now = state.refresh_status(ex.client, max_age_s=0)
                if (state.inventory_dirty or not active(now, local_table=True)
                        or not _copper_recipe_ready(item, state, now, check_space=False, table_ready=True)):
                    raise Replan(f"铜器合成前站位、装备槽或材料已变化：{item}")
            if not state.count(item) and not empty_slot_count(state):
                yield from ensure_slot(ready_pos)
                now = state.snapshot()
                if (_slot_name(state, slot) != item
                        and not _copper_recipe_ready(item, state, now, check_space=False, table_ready=True)):
                    raise Replan(f"铜器合成前装备槽或材料已变化：{item}")
            slots = empty_slot_count(state)
            if state.count(item):
                return slots
            if not copper_work_safe(state, now, client=ex.client):
                card_hit("C-048", f"在已就位工作台按近场警戒完成 {item} 合成准备")

            def check_request():
                # The recipe primitive has refreshed the bag and status again.
                now = state.st
                if (state.inventory_dirty or not active(now, local_table=True)
                        or not _copper_recipe_ready(item, state, now, check_space=False, table_ready=True)):
                    raise Replan(f"铜器提交前站位、装备槽或材料已变化：{item}")

            try:
                yield from craft_recipe(
                    ex, state, item, goal_qty=1, shelter_only=indoor, table_pos=ready_pos,
                    guard_nonstackable_output=True, check_request=check_request,
                )
            except EmptyCraftReceipt as receipt:
                _confirm_empty_receipt(ex, state, item, slot, receipt, scope=scope, stance=now["pos"],
                                       slots=slots, epoch=epoch)
            return slots

        try:
            if indoor:
                check_setup()
                if (ready_pos := shelter_crafting_table(ex, state, state.st)) is not None:
                    return (yield from craft_at_table(ready_pos))
            now = state.refresh_status(ex.client, max_age_s=0)
            return (yield from temp_station(
                ex, state, now, work=craft_at_table, check=check_setup, reuse=not indoor, ensure_space=ensure_slot,
                extend=not indoor,
            ))
        except TempStationUnavailable as exc:
            if exc.missing_supplies:
                card_hit("C-1175", f"{item} 无可达工作台且缺造台材料，挂起但允许原地补木解封")
                raise crafting_table_unavailable(supplies_can_wake=True) from exc
            # The loop deliberately skips ordinary cooldowns for temporary worksites.
            if not exc.nearby_hostile:
                self.mark_failed(cooldown_s=120.0)
                card_hit("C-1231", f"{item} 临时工作台站位失败，仅暂停该配方 120 秒")
            raise
        except Replan as err:
            mark_shelter_craft_path_blocked(ex, state, shelter, err, item=item)
            raise

    def run(self, ex, state):
        item = self.args["item"]
        slot = armor_equip_slot_for(item) or "hand"
        scope, epoch = state.world_scope(), ex._preempt_epoch
        refresh_inventory(ex, state)
        st = state.refresh_status(ex.client, max_age_s=0)
        slots = empty_slot_count(state)
        ingots_before = state.count("copper_ingot")
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.inventory_dirty
                or not copper_work_safe(state, st, client=ex.client) or not _copper_recipe_ready(item, state, st)):
            if not state.count(item):
                if reason := _copper_backoff_reason(item, state):
                    raise Replan(reason)
                if not slots:
                    card_hit("C-048", f"刷新背包后铜器让位：{item}，背包空位={slots}")
            raise Replan(f"无法安全装备 {item}：材料、空位或装备槽不满足")
        crafting = not state.count(item)
        if crafting:
            slots = yield from self._craft(ex, state, item, slot, st, scope, epoch)
        refresh_inventory(ex, state)
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.inventory_dirty
                or not copper_work_safe(state, st, local_table=crafting, client=ex.client)):
            raise Replan(f"当前位置已不适合装备 {item}")
        in_bag = _in_bag(state, item)
        if _slot_name(state, slot) != item:
            if not in_bag or (slot != "hand" and not _armor_slot_empty(state, slot)):
                raise Replan(f"未确认 {item} 入包或目标护甲槽已占用")
            receipt = ex.equip(item, slot, stop_on=("hurt", "death"))
            yield rec("equip", receipt, item=item, slot=slot)
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan(f"装备 {item} 被安全状态或世界变更中断")
            refresh_inventory(ex, state)
            st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.inventory_dirty
                or _slot_name(state, slot) != item):
            raise Replan(f"未确认装备 {item}")
        card_hit("C-048", f"确认装备 {item} 到 {slot}；入包={in_bag}，空位={slots}，"
                 f"铜锭={ingots_before}→{state.count('copper_ingot')}，护甲={st.get('armor_points')}")

    def verify_done(self, state, before_counts):
        item = self.args["item"]
        return "" if _slot_name(state, armor_equip_slot_for(item) or "hand") == item else f"未确认装备 {item}"
