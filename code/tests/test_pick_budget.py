import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.reserve import ReservationBook, reserved_item_counts
from mcagent.loop.starter_skills import MineStone
from mcagent.runtime import Replan
from mcagent.skills import base
from mcagent.skills.pick_budget import iron_pick_status
from mcagent.skills.testing import drive
from tests.test_loop_soak import RichGridWorld
from tests.test_starter_skills import StoneWorld


class PickWorld(RichGridWorld):
    def inventory(self, *args, **kwargs):
        inv = super().inventory(*args, **kwargs)
        for row in inv["items"]:
            if row["name"] == "iron_pickaxe":
                row["durability"] = [99, 250]
        return inv

    def craft(self, item, count=1, *, stop_on=None):
        if item != "iron_pickaxe":
            return super().craft(item, count, stop_on=stop_on)
        self.calls.append(("craft", {"item": item, "count": count}))
        for material, needed in (("iron_ingot", 3), ("stick", 2)):
            if self.items.get(material, 0) < needed:
                raise ApiError("missing_ingredients", material)
        self.items["iron_ingot"] -= 3
        self.items["stick"] -= 2
        self.items[item] = self.items.get(item, 0) + 1
        return {"crafted": item, "gained": 1}


class PickBudgetTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def world(self, **items):
        world = PickWorld(items={"cooked_beef": 16, **items}, blocks={(1, 64, 0): "crafting_table"})
        world.st.update(dimension="overworld", is_day=True)
        return world

    def test_single_iron_pick_protects_recipe_until_second_pick_arrives(self):
        world = self.world(iron_pickaxe=1, iron_ingot=5, stick=4)
        _, state = world.session()
        book = ReservationBook()
        self.assertEqual(reserved_item_counts(state, book), {"iron_ingot": 3, "stick": 2})
        self.assertEqual(book.available(state, "iron_ingot"), 2)
        self.assertEqual(book.available(state, "stick"), 2)
        self.assertFalse(book.reserve(state, "bucket", "iron_ingot", 3))

        world.items["diamond_pickaxe"] = 1
        state.set_inventory(world.inventory())
        self.assertEqual(reserved_item_counts(state, book), {})
        self.assertTrue(book.reserve(state, "bucket", "iron_ingot", 3))

    def test_ready_spare_and_replacement_use_existing_craft_order(self):
        for first_pick_held in (0, 1):
            with self.subTest(first_pick_held=first_pick_held):
                world = self.world(iron_pickaxe=first_pick_held, iron_ingot=3, stick=2,
                                   stone_pickaxe=1, crafting_table=1)
                ex, state = world.session()
                planner = CampaignPlanner(strategy="legacy")
                planner.record_skill_outcome("craft_iron_gear", ok=True,
                                             completed_advs={"minecraft:story/iron_tools"})
                skill = planner.select(state, []).skill
                self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "iron_pickaxe"))
                drive(skill, ex, state)
                self.assertEqual(state.count("iron_pickaxe"), 1 + first_pick_held)
                self.assertEqual(state.count("iron_ingot"), 0)

    def test_low_pick_only_blocks_stone_top_up_at_stock_floor(self):
        world = self.world(iron_pickaxe=1, cobblestone=32)
        _, state = world.session()
        planner = RulePlanner()
        self.assertEqual(iron_pick_status(state), "low")
        self.assertIsNone(planner._try_make("mine_stone", {"count": 8}, state))
        for row in state.inventory["items"]:
            if row["name"] == "iron_pickaxe":
                row["durability"] = [100, 250]
        self.assertEqual(iron_pick_status(state), "ok")
        self.assertIsNotNone(planner._try_make("mine_stone", {"count": 8}, state))
        world.items["cobblestone"] = 31
        state.set_inventory(world.inventory())
        self.assertIsNotNone(planner._try_make("mine_stone", {"count": 8}, state))

    def test_internal_recipe_cannot_spend_reserved_iron_behind_planner(self):
        world = self.world(iron_pickaxe=1, iron_ingot=3, stick=2)
        ex, state = world.session()
        planner = CampaignPlanner(strategy="legacy", mode="focus", focus_skill="craft_iron_gear",
                                  focus_args={"item": "bucket"})
        self.assertIsNone(planner.select(state, []).skill)
        with self.assertRaisesRegex(Replan, "不能动用备用铁镐预留"):
            ex.craft("shears")
        self.assertEqual(world.items["iron_ingot"], 3)
        self.assertNotIn("craft", ex.acts)

    def test_ordinary_night_fallback_does_not_open_new_stair(self):
        first_step = (1.5, 63.0, 0.5)
        blocks = {(1, 62, 0): "terracotta", (1, 63, 0): "terracotta"}
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                world = StoneWorld(blocks, failures={first_step: ApiError("timeout")})
                world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "附近未找到可安全挖掘"):
                    drive(MineStone(count=1, night_fallback=fallback), ex, state)
                self.assertEqual(world.moves, [] if fallback else [(first_step, 8.0)])
                if fallback:
                    self.assertNotIn("dig", ex.acts)
