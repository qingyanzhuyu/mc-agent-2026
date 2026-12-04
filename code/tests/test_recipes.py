"""合成腾格与失败后材料延迟退回的离线回归。"""
from math import pi
from unittest import TestCase
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.recipes import clear_craft_slot_before_request, craft_recipe, ensure_craft_slot
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_t1_recipes import FullCraftWorld


class FullBagCraftTests(TestCase):
    def test_crafts_table_in_mine_after_clearing_two_whole_stacks(self):
        world = FullCraftWorld({
            "oak_planks": 5, "cobblestone": 52, "cobbled_deepslate": 12,
            "redstone": 86, "smooth_basalt": 4,
        })
        world.st["pos"] = [2.5, 62, 0.5]
        ex, state = world.session()
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0))
        self.assertEqual(state.inventory["empty_slots"], 0)

        drive(craft_recipe(ex, state, "crafting_table"), ex)

        self.assertEqual(ex.acts, ["drop", "drop", "craft"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("cobblestone"), 52)
        self.assertEqual(state.count("redstone"), 86)
        self.assertEqual(state.inventory["empty_slots"], 1)

    def test_full_bag_with_only_essential_stock_blocks_mining_until_inventory_changes(self):
        world = FullCraftWorld({"oak_planks": 5, "diamond": 35 * 64})
        ex, state = world.session()
        planner = RulePlanner(min_verified="offline")
        skill = MineDiamond()
        self.assertEqual(state.inventory["empty_slots"], 0)
        with self.assertRaises(EnvBlocked) as ctx:
            drive(clear_craft_slot_before_request(ex, state, "crafting_table", state.inventory, can_clear=True), ex)
        self.assertEqual((ctx.exception.missing_predicate, ctx.exception.wake_on),
                         ("inventory:space", "inventory_changed"))
        self.assertEqual(ex.acts, [])

        planner.record_environment_block(skill, ctx.exception, state)
        planner.refresh_environment_blocks(state)
        self.assertIs(planner.environment_block(skill.attempted_scope), ctx.exception)
        world.items["diamond"] -= 64
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.attempted_scope))


class ShaftCraftWorld(FullCraftWorld):
    def __init__(self, *, rear_open):
        super().__init__({"cobblestone": 320, "stick": 8, "leaf_litter": 3})
        self.st.update(pos=[0.5, 12, 0.5], yaw=0.0, pitch=-0.3)
        for dx, dz in ((0, -1), (1, 0), (-1, 0), (0, 1)):
            if dz == 1 and rear_open:
                continue
            for step in (1, 2):
                for y in (12, 13):
                    self.blocks[dx * step, y, dz * step] = "stone"
        self.blocks[0, 12, -1] = "crafting_table"

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.calls.append(("look", {"yaw": yaw, "pitch": pitch}))
        self.st.update(yaw=yaw, pitch=pitch)
        return {"yaw": yaw, "pitch": pitch}


class CraftSlotThrowTests(TestCase):
    def test_faces_rear_corridor_and_waits_before_clearing_two_slots(self):
        world = ShaftCraftWorld(rear_open=True)
        ex, state = world.session()

        def settle(delay):
            self.assertGreaterEqual(delay, 0.1)
            world.calls.append(("settle", {}))

        with patch("mcagent.skills.declutter.sleep", side_effect=settle):
            drive(ensure_craft_slot(ex, state, state.inventory, None, item="stone_pickaxe", target_slots=2), ex)

        self.assertEqual(world.calls, [
            ("look", {"yaw": pi, "pitch": 0.0}),
            ("settle", {}),
            ("drop", {"item": "leaf_litter", "count": 3}),
            ("drop", {"item": "cobblestone", "count": 64}),
        ])
        self.assertEqual(state.inventory["empty_slots"], 2)

    def test_fully_enclosed_shaft_drops_without_turning_or_waiting(self):
        world = ShaftCraftWorld(rear_open=False)
        ex, state = world.session()

        with patch("mcagent.skills.declutter.sleep") as settle:
            drive(ensure_craft_slot(ex, state, state.inventory, None, item="stone_pickaxe"), ex)

        self.assertEqual(world.calls, [("drop", {"item": "leaf_litter", "count": 3})])
        settle.assert_not_called()
        self.assertEqual(state.inventory["empty_slots"], 1)

    def test_rechecks_safety_after_turning_before_dropping(self):
        world = ShaftCraftWorld(rear_open=True)
        ex, state = world.session()

        def check_safety():
            if world.st["yaw"] == pi:
                raise Replan("工作台已不安全")

        with patch("mcagent.skills.declutter.sleep"), self.assertRaisesRegex(Replan, "工作台已不安全"):
            drive(ensure_craft_slot(ex, state, state.inventory, check_safety, item="stone_pickaxe"), ex)

        self.assertEqual(world.calls, [("look", {"yaw": pi, "pitch": 0.0})])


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
