"""Night recovery must act only at a revalidated worksite, never travel to one."""
import time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import (
    NIGHT_LOCAL_FURNACE_WORKSITE, NIGHT_LOCAL_PICK_WORKSITE, CraftGear, EatFood, reset_world_memo,
)
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.mine_return import is_in_known_mine, record_mine_trail
from mcagent.skills.mining import night_mine_pick_ready
from mcagent.skills.recipes import craft_table_cooling
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


_FEET = (0.5, 28, 0.5)
_SIDE = (-1, 28, 0)
_TABLE = (0, 29, 1)
_PICK_STOCK = {"cobblestone": 3, "stick": 2}
_FURNACE_STOCK = {"cobblestone": 8, "raw_iron": 1}


class _SnowWorksite(RichGridWorld):
    def __init__(self, layers):
        super().__init__(
            pos=(0.5, 64 + (layers - 1) / 8, 0.5),
            blocks={(0, 63, 0): "stone", (0, 64, 0): "snow", (0, 64, -1): "crafting_table", (0, 66, 0): "stone"},
            items={**_FURNACE_STOCK, "stone_pickaxe": 1, "coal": 1},
        )
        self.layers = layers
        self.st.update(dimension="overworld", is_day=False, time_of_day=18000)

    def session(self):
        ex, state = super().session()
        # This is a recorded worksite, not a stair with a verified neighboring exit.
        record_mine_trail(state, [(0.5, 67, 3.5), (0.5, 66, 2.5), state.pos],
                          scope=state.world_scope())
        return ex, state

    def get_block(self, pos, *, use_cache=True):
        block = super().get_block(pos)
        if block["name"] == "snow":
            return {**block, "properties": {"layers": self.layers}}
        if block["name"] == "unobserved":
            return {}
        return block


class NightLocalCraftTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def session(self, *, items, table=_TABLE, trail=True, side_slot=False, enclosed=False):
        blocks = {(0, 27, 0): "stone", (1, 28, 0): "stone", (-1, 27, 0): "stone"}
        if enclosed:
            blocks.update({(x, y, z): "stone"
                           for x in range(-4, 5) for y in range(24, 34) for z in range(-4, 5)})
            del blocks[0, 28, 0], blocks[0, 29, 0]
        for x, z in ((-1, 0), (0, 1), (0, -1)):
            blocks[x, 28, z] = blocks[x, 29, z] = "stone"
        if side_slot:
            del blocks[_SIDE], blocks[-1, 29, 0]
        if table is not None:
            blocks[table] = "crafting_table"
        world = RichGridWorld(pos=_FEET, blocks=blocks, items=items)
        world.st.update(dimension="overworld", is_day=False, time_of_day=18000, health=10)
        ex, state = world.session()
        if trail:
            record_mine_trail(state, [(2.5, 30, 0.5), (1.5, 29, 0.5), _FEET], scope=state.world_scope())
        return world, ex, state

    def test_pick_uses_local_table_at_exact_safety_thresholds(self):
        world, ex, state = self.session(items={"cobblestone": 8, "stick": 4, "oak_log": 1})
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 10}
        state.set_status(world.status())
        before = world.blocks.copy()
        drive(CraftGear.for_night_mine_pick(), ex, state)
        self.assertEqual(world.items, {"stone_pickaxe": 1, "cobblestone": 5, "stick": 2, "oak_log": 1})
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(world.blocks, before)
        self.assertEqual(tuple(world.st["pos"]), _FEET)

    def test_pick_can_replace_zero_durability_tools(self):
        for broken in ("stone_pickaxe", "iron_pickaxe"):
            with self.subTest(broken=broken):
                world, ex, state = self.session(items={**_PICK_STOCK, broken: 1})
                inventory = world.inventory

                def damaged_inventory(*args, **kwargs):
                    result = inventory(*args, **kwargs)
                    for row in result["items"]:
                        if row["name"] == broken and row["count"] == 1:
                            row["durability"] = [0, 250]
                    return result

                with patch.object(world, "inventory", side_effect=damaged_inventory):
                    state.set_inventory(world.inventory())
                    drive(CraftGear.for_night_mine_pick(), ex, state)
                self.assertEqual(state.count("stone_pickaxe"), 2 if broken == "stone_pickaxe" else 1)
                self.assertEqual(ex.acts, ["craft"])

    def test_pick_makes_and_reclaims_its_own_workbench(self):
        world, ex, state = self.session(
            items={**_PICK_STOCK, "oak_log": 1, "stone_axe": 1}, table=None, side_slot=True,
        )
        memo_for(state).set_spawn((0, 64, 0))
        before = world.blocks.copy()
        drive(CraftGear.for_night_mine_pick(), ex, state)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(ex.acts, ["craft", "craft", "place", "craft", "dig"])
        placed, reclaimed = [call["pos"] for op, call in world.calls if op in ("place", "dig")]
        self.assertEqual(placed, reclaimed)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(world.blocks, before)
        self.assertEqual(tuple(world.st["pos"]), _FEET)

    def test_pick_requires_a_strict_mine_record_not_just_depth(self):
        world, ex, state = self.session(items=_PICK_STOCK, trail=False)
        memo_for(state).set_spawn((0, 64, 0))
        self.assertTrue(is_in_known_mine(state, _FEET))
        self.assertFalse(night_mine_pick_ready(state, state.st))
        with self.assertRaises(Replan):
            drive(CraftGear.for_night_mine_pick(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_pick_refuses_stale_dispatch_when_safety_or_ingredients_change(self):
        cases = (
            {"dimension": "the_nether"}, {"on_ground": None}, {"health": 9},
            {"nearest_hostile": {"name": "zombie", "dist": 9.9}}, {"in_water": True},
            {"is_day": True, "time_of_day": 1000}, "hurt", "shelter", "safe_mode",
            "better_pick", "stone", "mixed_planks", "wet_feet_block",
        )
        for condition in cases:
            with self.subTest(condition=condition):
                world, ex, state = self.session(items=_PICK_STOCK)
                skill = CraftGear.for_night_mine_pick()
                self.assertTrue(skill.can_start(state))
                if isinstance(condition, dict):
                    world.st.update(condition)
                elif condition == "hurt":
                    state.last_hurt_at = time.monotonic() - 4.0
                    state.last_hurt_info = {"source": "mob_attack"}
                elif condition == "shelter":
                    state.set_sealed_shelter({"dim": "overworld", "pos": _FEET})
                elif condition == "safe_mode":
                    state.safe_mode_until = time.monotonic() + 20.0
                elif condition == "better_pick":
                    world.items["iron_pickaxe"] = 1
                elif condition == "stone":
                    world.items.update(cobblestone=2, stone=1)
                elif condition == "mixed_planks":
                    world.items.update(stick=0, oak_planks=1, birch_planks=1)
                else:
                    world.blocks[0, 28, 0] = "water"
                with self.assertRaises(Replan) as stopped:
                    drive(skill, ex, state)
                if condition == "wet_feet_block":
                    self.assertIsInstance(stopped.exception, EnvBlocked)
                else:
                    self.assertNotIsInstance(stopped.exception, EnvBlocked)
                self.assertEqual(ex.acts, [])

    def test_pick_can_use_the_only_retreat_cell_without_digging_a_new_site(self):
        world, ex, state = self.session(
            items={**_PICK_STOCK, "crafting_table": 1}, table=None, side_slot=True, enclosed=True,
        )
        before = world.blocks.copy()
        drive(CraftGear.for_night_mine_pick(), ex, state)
        self.assertEqual(ex.acts, ["place", "craft", "dig"])
        placed, reclaimed = [tuple(call["pos"]) for op, call in world.calls if op in ("place", "dig")]
        self.assertIn(placed, {_SIDE, (-1, 29, 0)})
        self.assertEqual(placed, reclaimed)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(tuple(world.st["pos"]), _FEET)
        self.assertEqual(world.blocks, before)

    def test_night_idle_dispatches_both_entries_and_holds_after_worksite_miss(self):
        _, _, ready = self.session(items=_PICK_STOCK)
        self.assertEqual(RulePlanner().choose_urgent_survival_or_safe_mode(ready).skill.goal,
                         CraftGear.night_pick_scope)
        self.assertEqual(RulePlanner().choose_proactive_survival(ready).skill.goal, CraftGear.night_pick_scope)
        world, ex, blocked = self.session(items=_PICK_STOCK, table=None, enclosed=True)
        rules = RulePlanner()
        skill = rules.choose(blocked).skill
        self.assertEqual(skill.goal, CraftGear.night_pick_scope)
        with self.assertRaises(EnvBlocked) as miss:
            drive(skill, ex, blocked)
        rules.record_environment_block(skill, miss.exception, blocked)
        self.assertNotEqual(getattr(rules.choose(blocked).skill, "name", None), "craft_gear")
        world.items["coal"] = 1
        blocked.set_inventory(world.inventory())
        self.assertNotEqual(getattr(rules.choose(blocked).skill, "goal", None), CraftGear.night_pick_scope)
        world.blocks[_TABLE] = "crafting_table"
        world.items["stick"] += 1
        blocked.set_inventory(world.inventory())
        next_pick = rules.choose(blocked).skill
        self.assertEqual(next_pick.goal, CraftGear.night_pick_scope)
        drive(next_pick, ex, blocked)
        self.assertEqual(blocked.count("stone_pickaxe"), 1)

    def test_pick_rechecks_hazard_after_preparing_planks(self):
        world, ex, state = self.session(
            items={**_PICK_STOCK, "oak_log": 1}, table=None, side_slot=True,
        )
        craft = world.craft

        def craft_then_hazard(*args, **kwargs):
            result = craft(*args, **kwargs)
            world.st["nearest_hostile"] = {"name": "zombie", "dist": 9.0}
            return result

        with patch.object(world, "craft", side_effect=craft_then_hazard), self.assertRaises(Replan):
            drive(CraftGear.for_night_mine_pick(), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertNotIn(_SIDE, world.blocks)

    def test_furnace_uses_local_table_without_processing_unrelated_items(self):
        world, ex, state = self.session(items={**_FURNACE_STOCK, "oak_log": 1}, trail=False)
        before = world.blocks.copy()
        drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual(world.items, {"furnace": 1, "cobblestone": 0, "oak_log": 1, "raw_iron": 1})
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(world.blocks, before)

    def test_thin_snow_over_dry_support_allows_furnace_craft_in_place(self):
        for layers in (1, 2):
            with self.subTest(layers=layers):
                world = _SnowWorksite(layers)
                ex, state = world.session()
                table = (0, 64, -1)
                memo_for(state).record_station("crafting_table", table)
                before = world.blocks.copy()
                skill = RulePlanner(read_block=world.get_block).choose(state).skill
                self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "furnace"))
                drive(skill, ex, state)
                self.assertEqual(state.count("furnace"), 1)
                self.assertEqual(state.count("cobblestone"), 0)
                self.assertEqual(state.count("raw_iron"), 1)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(world.blocks, before)

    def test_furnace_does_not_retry_when_snow_support_is_missing_or_unsafe(self):
        for support in ("unobserved", "air", "water"):
            with self.subTest(support=support):
                world = _SnowWorksite(2)
                ex, state = world.session()
                memo_for(state).record_station("crafting_table", (0, 64, -1))
                rules = RulePlanner(read_block=world.get_block)
                craft = rules.choose(state).skill
                self.assertEqual((craft.name, craft.args["item"]), ("craft_gear", "furnace"))

                # Terrain changes without a corresponding stance or inventory update.
                world.blocks[0, 63, 0] = support
                with self.assertRaises(EnvBlocked) as stopped:
                    drive(craft, ex, state)
                self.assertEqual(stopped.exception.missing_predicate, NIGHT_LOCAL_FURNACE_WORKSITE)
                rules.record_environment_block(craft, stopped.exception, state)
                for _ in range(2):
                    next_skill = rules.choose(state).skill
                    if next_skill is not None and next_skill.name == "craft_gear":
                        self.assertNotEqual(next_skill.args["item"], "furnace")
                self.assertEqual(ex.acts, [])
                self.assertEqual(state.count("cobblestone"), 8)
                self.assertEqual(state.count("furnace"), 0)

    def test_furnace_returns_held_workbench_after_crafting(self):
        world, ex, state = self.session(
            items={**_FURNACE_STOCK, "crafting_table": 1}, table=None, side_slot=True,
        )
        before = world.blocks.copy()
        drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(ex.acts, ["place", "craft", "dig"])
        self.assertEqual(world.blocks, before)

    def test_furnace_never_clears_a_slot_to_make_the_temporary_workbench(self):
        world, ex, state = self.session(
            items={**_FURNACE_STOCK, "oak_planks": 5, "granite": 64}, table=None, side_slot=True,
        )
        inventory = world.inventory

        def full_inventory(*args, **kwargs):
            return {**inventory(*args, **kwargs), "empty_slots": 0}

        with patch.object(world, "inventory", side_effect=full_inventory), self.assertRaises(Replan):
            drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("oak_planks"), 5)
        self.assertEqual(state.count("granite"), 64)

    def test_furnace_without_safe_slot_suspends_before_consuming_wood(self):
        world, ex, state = self.session(
            items={**_FURNACE_STOCK, "oak_log": 1}, table=None, trail=False, enclosed=True,
        )
        world.blocks[-1, 29, 0] = "grass"
        before = world.blocks.copy()
        with self.assertRaises(EnvBlocked) as stopped:
            drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual(stopped.exception.missing_predicate, NIGHT_LOCAL_FURNACE_WORKSITE)
        self.assertEqual(stopped.exception.wake_on, "cell_or_inventory_changed")
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(world.blocks, before)

    def test_furnace_rechecks_footing_after_table_placement(self):
        world, ex, state = self.session(
            items={**_FURNACE_STOCK, "crafting_table": 1}, table=None, side_slot=True,
        )
        place = world.place

        def place_then_fall(*args, **kwargs):
            result = place(*args, **kwargs)
            world.st["on_ground"] = False
            return result

        with patch.object(world, "place", side_effect=place_then_fall), self.assertRaises(Replan):
            drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(state.count("furnace"), 0)

    def test_furnace_can_prepare_just_the_table_wood_when_placeable(self):
        world, ex, state = self.session(
            items={**_FURNACE_STOCK, "oak_log": 2}, table=None, side_slot=True,
        )
        drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual([call["item"] for op, call in world.calls if op == "craft"],
                         ["oak_planks", "crafting_table", "furnace"])
        self.assertEqual(ex.acts, ["craft", "craft", "place", "craft", "dig"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(state.count("stick"), 0)
        self.assertEqual(tuple(world.st["pos"]), _FEET)

    def test_furnace_preserves_station_window_cooling_after_timeout(self):
        world, ex, state = self.session(items=_FURNACE_STOCK, trail=False)
        with patch.object(world, "craft", side_effect=ApiError("window_timeout", "window_timeout")):
            with self.assertRaises(Replan):
                drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertTrue(craft_table_cooling(state, _TABLE))
        self.assertEqual(ex.acts, ["craft"])
        with self.assertRaises(EnvBlocked) as stopped:
            drive(CraftGear.for_night_furnace(read_block=world.get_block), ex, state)
        self.assertEqual(stopped.exception.missing_predicate, NIGHT_LOCAL_FURNACE_WORKSITE)
        self.assertEqual(ex.acts, ["craft"])


class NightEatTests(unittest.TestCase):
    def session(self, intact=True):
        cap = (0, 66, 0)
        world = RichGridWorld(blocks={cap: "stone"} if intact else {}, items={"apple": 1, "cooked_beef": 1})
        world.st.update(dimension="overworld", is_day=False, time_of_day=18000, food=9)
        ex, state = world.session()
        state.set_sealed_shelter({"dim": "overworld", "pos": world.st["pos"], "cap": cap})
        skill = EatFood()
        skill.shelter_only = True
        return cap, world, ex, state, skill

    def test_shelter_eating_revalidates_seal_and_preserves_food_order(self):
        for intact in (False, True):
            with self.subTest(intact=intact):
                _, _, ex, state, skill = self.session(intact)
                if intact:
                    drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["use_item"])
                    self.assertEqual(state.count("cooked_beef"), 0)
                    self.assertEqual(state.count("apple"), 1)
                else:
                    with self.assertRaises(Replan):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, [])

    def test_shelter_eating_revalidates_seal_before_fallback_item(self):
        cap, world, ex, state, skill = self.session()

        def missing_food(*args, **kwargs):
            del world.blocks[cap]
            raise ApiError("missing_item", "missing cooked_beef")

        with patch.object(world, "use_item", side_effect=missing_food), self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["use_item"])
        self.assertEqual(state.count("apple"), 1)

    def test_surface_night_recovery_aborts_on_fresh_hostile_status(self):
        world = RichGridWorld(items={"apple": 1})
        world.st.update(dimension="overworld", is_day=False, time_of_day=18000, health=11, food=9)
        ex, state = world.session()
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 11}
        skill = EatFood()
        skill.night_recovery = True
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
