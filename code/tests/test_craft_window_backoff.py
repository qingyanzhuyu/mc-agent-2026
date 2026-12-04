"""故障注入：合成窗口的跨配方退避与扣料后的止损。"""
from unittest import TestCase
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.loop.starter_skills import CraftGear, _craft_with_space
from mcagent.runtime import Replan
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.nav import SegmentedRouteLimit
from mcagent.skills.recipes import _table_position, craft_once, craft_recipe, craft_window_backoff_reason
from mcagent.skills.survival_camp import _craft_until
from mcagent.skills.survival_farm import _craft_wooden_hoe
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_camp_chest_mixed_planks import camp_setup_fixture
from test_t1_recipes import CraftWorld, FullCraftWorld


_SLOT_TIMEOUT = "Event updateSlot:0 did not fire within timeout of 20000ms"


class CraftWindowBackoffTests(TestCase):
    def setUp(self):
        self.now = 100.0
        self.enterContext(patch("mcagent.skills.recipes.time.monotonic", side_effect=lambda: self.now))
        self.enterContext(patch("mcagent.skills.recipes.time.sleep"))
        self.enterContext(patch("mcagent.skills.survival_food.monotonic", side_effect=lambda: self.now))

    def _arrive_after_50ms(self, world, item):
        def advance(delay):
            self.now += delay
            if any(op == "craft" and args["item"] == item for op, args in world.calls) and self.now >= 100.05:
                world.items[item] = 1

        return patch("mcagent.skills.recipes.time.sleep", side_effect=advance)

    def test_bed_dye_and_wool_confirm_delayed_two_by_two_output(self):
        for item, stock in (("white_dye", {"bone_meal": 1}), ("blue_wool", {"white_wool": 1, "blue_dye": 1})):
            with self.subTest(item=item):
                self.now = 100.0
                world = CraftWorld(items=stock, crafts=[({"gained": 0}, dict.fromkeys(stock, -1))])
                ex, state = world.session()
                with self._arrive_after_50ms(world, item):
                    steps = drive(_craft_until(ex, state, item, 1, 1, "合成床材料"), ex)

                self.assertEqual(state.count(item), 1)
                self.assertEqual([(step["op"], step["result"]["gained"]) for step in steps], [("craft", 1)])
                self.assertEqual(ex.acts, ["craft"])

    def test_full_craft_preserves_recent_pickups_and_recipe_materials(self):
        world = FullCraftWorld(
            {"cobblestone": 256, "raw_copper": 64, "flint": 128, "iron_ingot": 2, "iron_pickaxe": 1},
            craft_pickups=[{"poppy": 4}],
        )
        world.items["moss_block"] -= 64
        world.crafts.clear()
        world.crafts.append(({"gained": 1}, {"flint": -1, "iron_ingot": -1, "flint_and_steel": 1}))
        ex, state = world.session()
        book = ReservationBook()
        self.assertTrue(book.reserve(state, "smelt", "raw_copper", 64))
        bind_reservation_book(state, book)

        steps = drive(craft_recipe(ex, state, "flint_and_steel"), ex)

        self.assertEqual(steps[0]["error_code"], "inventory_full")
        self.assertEqual([(s["item"], s["count"]) for s in steps if s["op"] == "drop"],
                         [("cobblestone", 64), ("cobblestone", 64)])
        self.assertEqual(state.count("poppy"), 4)
        self.assertEqual(state.count("raw_copper"), 64)
        self.assertEqual(state.count("flint"), 127)
        self.assertEqual(state.count("flint_and_steel"), 1)

    def test_bounded_direct_approach_reaches_dry_table_after_segment_limit(self):
        table = (8, 67, 0)
        world = CraftWorld(items={}, tables=[table])
        world.blocks[(0, 63, 0)] = world.blocks[(7, 66, 0)] = world.blocks[(8, 66, 0)] = "stone"
        ex, state = world.session()

        def land_next_to_table(*_, pos, rng, **__):
            self.assertEqual((pos, rng), (list(table), 2))
            world.st["pos"] = [7.5, 67, 0.5]
            return {"pos": world.st["pos"]}

        def approach():
            chosen = yield from _table_position(ex, state)
            self.assertEqual(chosen, list(table))

        with (patch("mcagent.skills.nav.move_segmented", side_effect=SegmentedRouteLimit("no dry waypoints")),
              patch.object(world, "move_to", side_effect=land_next_to_table)):
            drive(approach(), ex)

        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(state.pos, [7.5, 67, 0.5])

    def test_hay_to_bread_confirms_delayed_three_by_three_output_without_resubmitting(self):
        table = (2, 64, 0)
        world = CraftWorld(items={"hay_block": 1}, tables=[table], crafts=[
            ({"gained": 9}, {"hay_block": -1, "wheat": 9}),
            ({"gained": 0}, {"wheat": -3}),
        ])
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table, dimension="overworld")
        with self._arrive_after_50ms(world, "bread"):
            steps = drive(GatherFood(cook=False, target_restore=5)._craft_hay(ex, state, deadline=110), ex)

        self.assertEqual((state.count("bread"), state.count("wheat")), (1, 6))
        self.assertEqual([(step["item"], step["result"]["gained"]) for step in steps], [("wheat", 9), ("bread", 1)])
        self.assertEqual(ex.acts, ["craft", "craft"])

    def test_spent_dye_receipt_backs_off_hay_unpacking_in_the_same_inventory_window(self):
        world = CraftWorld(items={"bone_meal": 1, "hay_block": 1}, crafts=[
            ({"gained": 0}, {"bone_meal": -1}),
        ])
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "gained=0.*材料减少"):
            drive(_craft_until(ex, state, "white_dye", 1, 1, "合成染料"), ex)
        with self.assertRaisesRegex(Replan, "2×2 槽位确认故障退避"):
            drive(GatherFood(cook=False, target_restore=5)._craft_hay(ex, state, deadline=110), ex)

        self.assertEqual(state.count("hay_block"), 1)
        self.assertEqual(ex.acts, ["craft"])

    def test_hay_to_bread_stops_batching_when_output_is_not_confirmed(self):
        table = (2, 64, 0)
        world = CraftWorld(items={"wheat": 9}, tables=[table], crafts=[({"gained": 0}, {"wheat": -3})])
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table, dimension="overworld")

        drive(GatherFood(cook=False, target_restore=5)._craft_hay(ex, state, deadline=110), ex)

        self.assertEqual((state.count("bread"), state.count("wheat")), (0, 6))
        self.assertEqual(ex.acts, ["craft"])

    def test_spent_update_slot_latches_the_inventory_window_after_two_chunks(self):
        fail = (ApiError("window_timeout", _SLOT_TIMEOUT), {"jungle_log": -1})
        world = CraftWorld(
            items={"jungle_log": 4, "stick": 2, "crafting_table": 1},
            crafts=[fail, fail, fail],
        )
        ex, state = world.session()
        pick = CraftGear(item="wooden_pickaxe")

        self.assertTrue(pick.can_start(state))
        with self.assertRaisesRegex(Replan, "updateSlot:0.*材料减少"):
            drive(craft_recipe(ex, state, "jungle_planks"), ex)
        self.assertIn("剩余 30.0s", craft_window_backoff_reason(state, "stick"))
        self.now += 30
        self.assertIn("换区块", craft_window_backoff_reason(state, "jungle_planks"))

        world.st["pos"] = [16.5, 64.0, 0.5]
        state.set_status(world.status())
        self.assertTrue(pick.can_start(state))
        with self.assertRaisesRegex(Replan, "updateSlot:0.*重连"):
            drive(craft_recipe(ex, state, "jungle_planks"), ex)

        self.now += 301
        world.st["pos"] = [32.5, 64.0, 0.5]
        state.set_status(world.status())
        self.assertIn("重连", craft_window_backoff_reason(state, "jungle_planks"))
        self.assertIn("重连", craft_window_backoff_reason(state, "stick"))
        self.assertFalse(pick.can_start(state))
        self.assertIn("重连", CraftGear.blocked(state))
        with self.assertRaisesRegex(Replan, "重连"):
            drive(pick.run(ex, state), ex)
        with self.assertRaisesRegex(Replan, "重连"):
            drive(craft_recipe(ex, state, "jungle_planks"), ex)
        self.assertEqual([args["item"] for op, args in world.calls if op == "craft"],
                         ["jungle_planks", "jungle_planks"])
        self.assertEqual(world.items["jungle_log"], 2)

    def test_inventory_latch_survives_three_by_three_progress_but_not_disconnect(self):
        fail = (ApiError("window_timeout", _SLOT_TIMEOUT), {"acacia_log": -1})
        world = CraftWorld(
            items={"acacia_log": 9, "acacia_planks": 3, "stick": 2, "crafting_table": 1},
            tables=[(18, 64, 0)],
            crafts=[
                fail, fail,
                ({"gained": 1, "used_table": True}, {"wooden_hoe": 1, "acacia_planks": -2, "stick": -2}),
                ({"gained": 4}, {"acacia_planks": 4, "acacia_log": -1}),
            ],
        )
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "updateSlot:0"):
            drive(craft_recipe(ex, state, "acacia_planks", goal_qty=7), ex)
        self.now += 30
        world.st["pos"] = [16.5, 64.0, 0.5]
        state.set_status(world.status())
        with self.assertRaisesRegex(Replan, "updateSlot:0"):
            drive(craft_recipe(ex, state, "acacia_planks", goal_qty=7), ex)
        self.assertTrue(CraftGear(item="wooden_pickaxe").can_start(state))
        drive(_craft_wooden_hoe(ex, state), ex)
        world.st["dimension"] = "the_nether"
        state.set_status(world.status())
        self.assertIn("重连", craft_window_backoff_reason(state, "acacia_planks"))

        with patch.object(world, "events", return_value={"events": [{"seq": 1, "type": "disconnected"}],
                                                         "last_seq": 1}):
            state.drain(world)
        drive(craft_recipe(ex, state, "acacia_planks", goal_qty=5), ex)
        self.assertEqual([args["item"] for op, args in world.calls if op == "craft"],
                         ["acacia_planks", "acacia_planks", "wooden_hoe", "acacia_planks"])
        self.assertEqual((state.count("wooden_hoe"), state.count("acacia_planks")), (1, 5))

    def test_spent_empty_receipt_blocks_both_callers_even_with_no_retry_budget(self):
        for runner in (_craft_with_space, craft_recipe):
            with self.subTest(runner=runner.__name__):
                world = CraftWorld(
                    items={"acacia_planks": 3, "acacia_log": 9},
                    crafts=[({"gained": 0}, {"acacia_planks": -1})],
                )
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "gained=0.*材料减少"):
                    drive(runner(ex, state, "stick", empty_retries=0), ex)
                self.now += 31
                with self.assertRaisesRegex(Replan, "换区块"):
                    drive(_craft_wooden_hoe(ex, state), ex)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(state.count("acacia_log"), 9)

    def test_empty_table_receipt_rechecks_inventory_without_latching_either_window(self):
        table = (2, 64, 0)
        receipt = {"crafted": "chest", "gained": 0, "used_table": True, "inventory": {"oak_planks": 3}}
        for arrival_poll in (2, 4, None):
            with self.subTest(arrival_poll=arrival_poll):
                world = CraftWorld(items={"oak_planks": 11}, tables=[table],
                                   crafts=[(receipt, {"oak_planks": -8})])
                ex, state = world.session()
                inventory = world.inventory
                polls = 0

                def read_inventory():
                    nonlocal polls
                    polls += 1
                    if polls == arrival_poll:
                        world.items["chest"] = 1
                    return inventory()

                with patch.object(world, "inventory", side_effect=read_inventory):
                    result = craft_once(ex, state, "chest", 0, {"oak_planks": 11}, table_pos=table)

                if arrival_poll is None:
                    self.assertEqual(result, receipt)
                else:
                    self.assertEqual(result, {**receipt, "gained": 1, "recovered": True})
                self.assertEqual(polls, arrival_poll or 4)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(craft_window_backoff_reason(state, "stick"), "")
                self.assertEqual(craft_window_backoff_reason(state, "chest"), "")

    def test_camp_setup_places_chest_after_delayed_inventory_sync(self):
        world, ex, state = camp_setup_fixture(birch_logs=1)
        craft, inventory = world.craft, world.inventory
        pending = 0

        def delayed_craft(item, count=1, *, stop_on=None):
            nonlocal pending
            receipt = craft(item, count, stop_on=stop_on)
            if item != "chest":
                return receipt
            pending = world.items.pop(item)
            return {**receipt, "gained": 0}

        def read_inventory(*args, **kwargs):
            nonlocal pending
            snapshot = inventory(*args, **kwargs)
            if pending:
                world.items["chest"] = pending  # Visible starting from the second read.
                pending = 0
            return snapshot

        with (
            patch.object(world, "craft", side_effect=delayed_craft),
            patch.object(world, "inventory", side_effect=read_inventory),
        ):
            drive(ManageCampChest(mode="setup"), ex, state)

        chest_pos = memo_for(state).get_camp()["chest"]
        self.assertEqual(world.blocks[tuple(chest_pos)], "chest")
        self.assertEqual([args["item"] for op, args in world.calls if op == "craft"],
                         ["birch_planks", "chest"])

    def test_three_by_three_streak_resets_after_product_or_world_change(self):
        fail = (ApiError("window_timeout", _SLOT_TIMEOUT), {"cobblestone": -1})
        world = CraftWorld(
            items={"cobblestone": 16, "stick": 8, "acacia_log": 9}, tables=[(2, 64, 0)],
            crafts=[fail, fail, ({"gained": 1}, {"stone_axe": 1, "cobblestone": -3, "stick": -2}), fail, fail],
        )
        ex, state = world.session()
        for delay in (30, 120):
            with self.assertRaisesRegex(Replan, "window_timeout"):
                drive(craft_recipe(ex, state, "stone_axe"), ex)
            self.assertIn(f"剩余 {delay:.1f}s", craft_window_backoff_reason(state, "furnace"))
            self.assertEqual(craft_window_backoff_reason(state, "acacia_planks"), "")
            self.now += delay
        drive(craft_recipe(ex, state, "stone_axe"), ex)
        with self.assertRaisesRegex(Replan, "window_timeout"):
            drive(_craft_with_space(ex, state, "stone_axe"), ex)
        self.assertIn("剩余 30.0s", craft_window_backoff_reason(state, "furnace"))
        world.st["dimension"] = "the_nether"
        state.set_status(world.status())
        self.assertEqual(craft_window_backoff_reason(state, "furnace"), "")
        with self.assertRaisesRegex(Replan, "window_timeout"):
            drive(_craft_with_space(ex, state, "stone_axe"), ex)
        self.assertIn("剩余 30.0s", craft_window_backoff_reason(state, "furnace"))
