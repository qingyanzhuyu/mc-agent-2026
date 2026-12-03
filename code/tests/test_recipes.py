"""合成失败后材料延迟退回的离线回归。"""
from unittest import TestCase
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.recipes import craft_recipe
from mcagent.skills.testing import drive
from test_t1_recipes import FullCraftWorld


class DelayedCraftReturnWorld(FullCraftWorld):
    table = (2, 64, 0)

    def __init__(self, *, restore_on_read=None):
        super().__init__({"diamond": 4, "diorite": 1}, craft_pickups=[{"granite": 1}])
        self.blocks[self.table] = "crafting_table"
        self.items["moss_block"] -= 64  # 腾一格，第一次请求前由拾取填满。
        self.crafts.clear()
        self.crafts.append(({"gained": 1}, {"diamond_boots": 1, "diamond": -4}))
        self.restore_on_read = restore_on_read
        self.held_diamonds = 0
        self.return_reads = 0

    def craft(self, item, count=1, *, stop_on=None):
        try:
            return super().craft(item, count, stop_on=stop_on)
        except ApiError as exc:
            if exc.code == "inventory_full":
                self.held_diamonds = self.items.pop("diamond")
            raise

    def inventory(self, timeout=10):
        if self.held_diamonds:
            self.return_reads += 1
            if self.return_reads == self.restore_on_read:
                self.items["diamond"] = self.held_diamonds
                self.held_diamonds = 0
        return super().inventory(timeout)


class CraftMaterialReturnTests(TestCase):
    def test_inventory_full_waits_for_diamonds_then_crafts_boots(self):
        world = DelayedCraftReturnWorld(restore_on_read=3)
        ex, state = world.session()

        with patch("mcagent.skills.recipes.time.sleep"):
            drive(craft_recipe(ex, state, "diamond_boots", table_pos=world.table), ex)

        self.assertEqual(ex.acts, ["craft", "drop", "craft"])
        self.assertEqual(state.count("diamond_boots"), 1)
        self.assertEqual(state.count("diamond"), 0)

    def test_inventory_full_stops_if_diamonds_do_not_return(self):
        world = DelayedCraftReturnWorld()
        ex, state = world.session()

        with patch("mcagent.skills.recipes.time.sleep") as wait:
            with self.assertRaisesRegex(Replan, r"合成 diamond_boots 缺材料.*diamond ×4"):
                drive(craft_recipe(ex, state, "diamond_boots", table_pos=world.table), ex)

        self.assertEqual(ex.acts, ["craft", "drop"])
        self.assertEqual(wait.call_count, 6)

    def test_inventory_full_rechecks_safety_before_polling(self):
        world = DelayedCraftReturnWorld(restore_on_read=3)
        ex, state = world.session()

        with patch("mcagent.skills.recipes.time.sleep") as wait:
            def check_request():
                if wait.called:
                    raise Replan("工作台已不安全")

            with self.assertRaisesRegex(Replan, "工作台已不安全"):
                drive(craft_recipe(ex, state, "diamond_boots", table_pos=world.table,
                                   check_request=check_request), ex)

        self.assertEqual(ex.acts, ["craft", "drop"])
        self.assertEqual(world.held_diamonds, 4)
