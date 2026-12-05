"""Offline regressions for C-1343's surface and mining supplies."""
import math
from time import monotonic
import unittest
from unittest.mock import patch

from mcagent.loop.starter_skills import GatherWood
from mcagent.runtime import EnvBlocked
from mcagent.skills.base import rec
from mcagent.skills.iron import SmeltIron, carried_iron_input_count
from mcagent.skills.nav import NoObservedWaypoint
from mcagent.skills.supply_route import place_one_cell_bridge
from mcagent.skills.survival_farm import farm_food_wheat
from mcagent.skills.survival_food import GatherFood, remembered_food_herd
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_iron import IronWorld
from tests.test_sprint1_survival_food import FoodWorld


class SupplyWorld(GridWorld):
    passive_dig_drops = frozenset({"oak_log"})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.st.update(is_day=True, dimension="overworld")
        self.entities = []

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        return {**inv, "empty_slots": 36 - len(inv["items"])}

    def get_entities(self, radius=32, types=None):
        return {"entities": [row for row in self.entities if math.dist(row["pos"], self.st["pos"]) <= radius
                             and (types is None or row["name"] in types)]}

    def find_blocks(self, types=None, radius=16, limit=64, **_):
        rows = sorted((math.dist(cell, self.st["pos"]), cell, name) for cell, name in self.blocks.items()
                      if (types is None or name in types) and math.dist(cell, self.st["pos"]) <= radius)
        return {"blocks": [{"name": name, "pos": list(cell)} for _, cell, name in rows[:limit]]}

    def dig(self, pos, collect=True, **kwargs):
        result = super().dig(pos, collect=collect, **kwargs)
        if collect and result["dug"] in ("coal_ore", "deepslate_coal_ore"):
            self.items[result["dug"]] -= 1
            self.items["coal"] = self.items.get("coal", 0) + 1
        return result


class CharcoalWorld(SupplyWorld):
    """Script immediate witnessed batches; no test waits for Minecraft ticks."""

    def __init__(self, *, logs, recipe):
        super().__init__(blocks={(0, 63, 0): "stone", (1, 64, 0): "furnace"},
                         items={"raw_iron": 1, "oak_planks": 2, "oak_log": logs})
        self.recipe = recipe
        self.sections = {"input": [], "fuel": [], "output": []}
        self.puts = []

    def advancements(self, status="completed", include_recipes=False):
        rows = [{"id": "minecraft:recipes/misc/charcoal", "status": "completed"}] if self.recipe else []
        return {"ready": True, "advancements": rows if include_recipes else []}

    def window_view(self, target, *, stop_on=None):
        return {"window": "furnace", "sections": {key: list(rows) for key, rows in self.sections.items()},
                "info": {"burning": False, "fuel_left": 0}}

    def window_act(self, target, ops, *, stop_on=None):
        for op in ops:
            if op["op"] == "put":
                item, qty, section = op["item"], op["count"], op["to"]
                self._need(item)
                self.items[item] -= qty
                self.sections[section] = [{"name": item, "count": qty}]
                self.puts.append((section, item))
                if self.sections["input"] and self.sections["fuel"]:
                    raw = self.sections["input"][0]
                    output = {"oak_log": "charcoal", "raw_iron": "iron_ingot"}[raw["name"]]
                    self.sections = {"input": [], "fuel": [], "output": [{"name": output, "count": raw["count"]}]}
            else:
                section = op["from"]
                row, = self.sections[section]
                self.items[row["name"]] = self.items.get(row["name"], 0) + row["count"]
                self.sections[section] = []
        return {}


class SurfaceSupplyTests(unittest.TestCase):
    def test_small_wood_order_harvests_sixteen_from_observed_forest(self):
        logs = {(x, y, z): "oak_log" for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
                for y in range(64, 68)}
        blocks = {(x, 63, z): "stone" for x in range(-4, 5) for z in range(-4, 5)} | logs
        world = SupplyWorld(blocks=blocks, items={"iron_axe": 1})
        ex, state = world.session()
        drive(GatherWood(count=1), ex, state)
        self.assertEqual(state.count("oak_log"), 16)

    def test_single_water_cell_bridge_requires_both_dry_supported_banks(self):
        blocks = {(0, 63, 0): "stone", (1, 63, 0): "water", (2, 63, 0): "stone"}
        for far_bank in (True, False):
            with self.subTest(far_bank=far_bank):
                world = SupplyWorld(blocks=blocks if far_bank else blocks | {(2, 63, 0): "water"},
                                    items={"cobblestone": 2})
                ex, state = world.session()
                drive(place_one_cell_bridge(ex, state, (1, 63, 0), gap_kind="water"), ex)
                self.assertEqual(ex.acts, ["place"] if far_bank else [])
                self.assertEqual(world.blocks[1, 63, 0], "cobblestone" if far_bank else "water")

    def test_memorized_far_herd_is_available_in_daylight_only(self):
        world = SupplyWorld(items={"stone_sword": 1})
        ex, state = world.session()
        for species in ("cow", "pig", "chicken", "sheep"):
            with self.subTest(species=species):
                memo = memo_for(state)
                self.assertTrue(memo.record_landmark(f"{species}_flock", (80, 64, 0)))
                self.assertTrue(remembered_food_herd(state, state.st))
                stock = GatherFood.for_surface_stock()
                self.assertEqual(stock.args["target_cooked"], 10)
                self.assertTrue(stock.can_start(state))
                self.assertFalse(remembered_food_herd(state, {**state.st, "is_day": False}))
                memo.remove_landmarks((f"{species}_flock",), (80, 64, 0), dimension="overworld", radius=0)

    def test_fully_fed_stock_candidate_stops_at_ten_cooked_portions(self):
        world = SupplyWorld(items={"stone_sword": 1, "cooked_beef": 9})
        ex, state = world.session()
        memo_for(state).record_landmark("cow_flock", (80, 64, 0))
        self.assertEqual(state.st["food"], 20)
        self.assertTrue(GatherFood.for_surface_stock().can_start(state))
        world.items["cooked_beef"] += 1
        state.invalidate_inventory()  # Script a pickup which changes the server inventory.
        state.refresh_inventory(ex.client)
        self.assertFalse(GatherFood.for_surface_stock().can_start(state))

    def test_fully_fed_stock_candidate_cooks_and_keeps_the_tenth_portion(self):
        class StockFoodWorld(FoodWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                return {**inv, "empty_slots": 36 - len(inv["items"])}

        world = StockFoodWorld(items={"cooked_beef": 9, "beef": 2, "coal": 1},
                               blocks={(1, 64, 0): "furnace"})
        ex, state = world.session()
        skill = GatherFood.for_surface_stock()
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(state.count("cooked_beef"), 10)
        self.assertEqual(state.count("beef"), 1)

    def test_camp_wheat_skips_soil_inside_camp_and_plants_four_irrigated_cells(self):
        plots = ((0, 63, 1), (3, 63, 0), (0, 63, -3), (-3, 63, 0), (0, 63, 3))
        floor = {(x, 63, z): "stone" for x in range(-4, 5) for z in range(-4, 5)}
        water = ((1, 63, 1), (4, 63, 0), (0, 63, -4), (-4, 63, 0), (0, 63, 4))
        world = SupplyWorld(blocks=floor | dict.fromkeys(plots, "farmland") | dict.fromkeys(water, "water"),
                            items={"wheat_seeds": 5, "wooden_hoe": 1})
        ex, state = world.session()

        def plant(pos, entity_id, item, **_):
            self.assertIsNone(entity_id)
            self.assertEqual(item, "wheat_seeds")
            self.assertIn(tuple(pos), plots[1:])
            self.assertEqual(world.blocks[tuple(pos)], "farmland")
            x, y, z = pos
            world.blocks[x, y + 1, z] = "wheat"
            world.items[item] -= 1
            world.invalidate_block_cache()
            return {}

        with patch.object(world, "interact", create=True, side_effect=plant):
            drive(farm_food_wheat(ex, state, deadline=monotonic() + 15, camp=(0, 64, 0)), ex)
        self.assertEqual(state.count("wheat_seeds"), 1)
        self.assertEqual(ex.acts.count("interact"), 4)

    def test_far_herd_leg_rechecks_position_near_the_memo_anchor(self):
        world = SupplyWorld(items={"stone_sword": 1})
        ex, state = world.session()
        memo_for(state).record_landmark("cow_flock", (84, 64, 0))
        reached = []

        def walk(executor, _state, target, **kwargs):
            self.assertEqual(target, (84.5, 64, 0.5))
            self.assertFalse(kwargs["allow_edits"])
            landing = (30.5, 64, 0.5) if not reached else target
            reached.append(landing)
            yield rec("move_to", executor.move_to(pos=landing, rng=0.4), pos=landing)
            return {"ok": landing == target}

        skill = GatherFood.for_surface_stock()
        with patch("mcagent.skills.survival_food.move_or_fallback", side_effect=walk):
            drive(skill._follow_food_landmark(ex, state, state.st, monotonic() + 60,
                                             epoch=ex._preempt_epoch), ex)
        self.assertEqual(tuple(state.pos), (84.5, 64, 0.5))
        self.assertEqual(ex.acts, ["move_to", "move_to"])

    def test_full_bag_with_legal_prey_requests_a_slot_not_a_new_search(self):
        world = SupplyWorld(items={"stone_sword": 1, **{f"reserved_{i}": 64 for i in range(35)}})
        world.entities = [{"name": "cow", "type": "animal", "id": 1, "pos": [1.5, 64, 0.5], "health": 10}]
        ex, state = world.session()
        state.completed_advancements.add("husbandry/breed_an_animal")
        skill = GatherFood()
        with patch("mcagent.skills.survival_food.drop_junk_in_place", return_value=iter(())):
            with self.assertRaises(EnvBlocked) as caught:
                drive(skill._hunt_animals(ex, state, set(), 0, monotonic() + 10,
                                          before_forage=state.st, epoch=ex._preempt_epoch, seen_prey=set()), ex)
        self.assertEqual(caught.exception.missing_predicate, "inventory:space")
        self.assertEqual(caught.exception.wake_on, "inventory_changed")
        self.assertEqual(ex.acts, [])


class IronSupplyTests(unittest.TestCase):
    def test_radar_coal_is_preferred_to_planks_before_iron_furnace(self):
        coal = (2, 64, 0)
        world = SupplyWorld(blocks={coal: "deepslate_coal_ore"},
                            items={"stone_pickaxe": 1, "oak_planks": 8, "raw_iron": 3})
        ex, state = world.session()
        memo_for(state).ingest_find_blocks({"blocks": [{"name": "deepslate_coal_ore", "pos": list(coal)}]},
                                           radar_tags={"deepslate_coal_ore": ()})
        # The short scan omitted this cell; the earlier exposed hit still needs a fresh block check.
        with patch.object(world, "find_blocks", return_value={"blocks": []}):
            skill = SmeltIron(count=3)
            drive(skill._prefer_iron_coal(ex, state, 3, allow_approach=False), ex)
        self.assertEqual(state.count("coal"), 1)
        self.assertEqual(skill._fuel_plan(state, 3), [("coal", 1, 3)])
        self.assertFalse(memo_for(state).query("coal_ore"))

    def test_carried_iron_includes_silk_touch_ores_and_raw_blocks(self):
        world = SupplyWorld(items={"iron_ore": 2, "deepslate_iron_ore": 1, "raw_iron_block": 1})
        _, state = world.session()
        self.assertEqual(carried_iron_input_count(state), 12)
        self.assertEqual(SmeltIron(count=6, stock_only=True)._trip_target_count(state), 6)

    def test_charcoal_requires_seen_recipe_and_spare_logs(self):
        for logs, recipe, makes_charcoal in ((17, True, True), (17, False, False), (16, True, False)):
            with self.subTest(logs=logs, recipe=recipe):
                world = CharcoalWorld(logs=logs, recipe=recipe)
                ex, state = world.session()
                drive(SmeltIron(count=1, async_lease=False), ex, state)
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assertEqual(state.count("oak_log"), logs - int(makes_charcoal))
                self.assertEqual(("fuel", "charcoal") in world.puts, makes_charcoal)

    def test_same_level_iron_approach_uses_one_confirmed_cobblestone_tread(self):
        ore = (5, 64, 0)
        gap = (1, 63, 0)
        world = IronWorld(blocks={ore: "iron_ore", gap: "air"},
                          items={"stone_pickaxe": 1, "cobblestone": 1})
        ex, state = world.session()
        skill = SmeltIron(count=1)
        with patch("mcagent.skills.iron.move_segmented", side_effect=NoObservedWaypoint("no safe short-hop landing")):
            drive(skill._mine(ex, state, list(ore), ("iron_ore",), "raw_iron", allow_drift=True,
                              allow_surplus=False), ex)
        self.assertEqual(world.blocks[gap], "cobblestone")
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(world.st["pos"][1], 64)
