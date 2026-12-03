"""Offline regressions for the local, death-gated Overworld camp restart kit."""
import tempfile
import unittest
from pathlib import Path

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import Replan
from mcagent.skills.camp_access import observe_camp_deposit_access
from mcagent.skills.items import bare
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_sprint1_camp_base import CampGridWorld

CHEST = (1, 64, 0)
BULK = (0, 64, -1)
TABLE = (0, 64, 1)
TOOL_BAG = {"stone_pickaxe": 2, "wooden_pickaxe": 1}
MATERIAL_BAG = {"stone_pickaxe": 1, "cobblestone": 6, "stick": 4, "oak_log": 10}
RECIPE = {"cobblestone": 3, "stick": 2}


class RestartWorld(CampGridWorld):
    def inventory(self, timeout=10):
        result = super().inventory(timeout=timeout)
        stacks = []
        for stack in result["items"]:
            uses = {"wooden_pickaxe": 59, "stone_pickaxe": 131}.get(stack["name"])
            if uses is None:
                stacks.append({**stack, "slot": len(stacks)})
            else:
                for _ in range(stack["count"]):
                    stacks.append({**stack, "slot": len(stacks), "count": 1, "durability": [uses, uses]})
        return {**result, "items": stacks}

    def craft(self, item, count=1, *, stop_on=None):
        if bare(item) != "stone_pickaxe":
            return super().craft(item, count, stop_on=stop_on)
        self.calls.append(("craft", {"item": item, "count": count}))
        if not self._has_nearby_table():
            raise ApiError("no_window", "stone pickaxe requires a crafting table")
        self._consume_any(("cobblestone",), 3 * count)
        self._consume_any(("stick",), 2 * count)
        self.items["stone_pickaxe"] = self.items.get("stone_pickaxe", 0) + count
        return {"crafted": "stone_pickaxe", "count": count}


class PartialTakeWorld(RestartWorld):
    def window_act(self, target, ops, *, stop_on=None):
        if len(ops) < 2 or ops[0]["op"] != "take":
            return super().window_act(target, ops, stop_on=stop_on)
        receipt = super().window_act(target, ops[:1], stop_on=stop_on)
        view = self.window_view(target, stop_on=stop_on)
        raise ApiError("inventory_full", "only the first recipe row fit", {
            "done": receipt["done"], "failed_op": 1, "window": view,
        })


class RestartKitTests(unittest.TestCase):
    def scene(self, bag, *, table=True, stock=None, dim="overworld", night=False, world_type=RestartWorld):
        blocks = {CHEST: "chest", (0, 63, 0): "grass_block", (-1, 63, 0): "grass_block"}
        if table:
            blocks[TABLE] = "crafting_table"
        world = world_type(blocks=blocks, items=bag, dimension=dim, containers={CHEST: stock or {}})
        world.st.update(is_day=not night, time_of_day=14500 if night else 1000)
        ex, state = world.session()
        memo = memo_for(state)
        # A missing table deliberately has the same memo entry as a real one.
        memo.set_camp(CHEST, chest=CHEST, crafting_table=TABLE, stored_items=stock, dimension=dim)
        return world, ex, state, memo

    def select(self, state, *, observe=None):
        if observe is not None:
            observe_camp_deposit_access(observe, state)
        decision = RulePlanner(min_verified="offline", recon_interval_s=0).choose_proactive_survival(state)
        return decision.skill if decision else None

    def camp_mode(self, state, *, observe=None):
        skill = self.select(state, observe=observe)
        if skill is not None and skill.name == "manage_camp_chest":
            return skill.args["mode"]
        return None

    def camp_skill(self, ex, state, mode):
        skill = self.select(state, observe=ex)
        self.assertIsNotNone(skill)
        self.assertEqual((skill.name, skill.args["mode"]), ("manage_camp_chest", mode))
        return skill

    @staticmethod
    def respawn(world, state):
        world.items.clear()
        state.set_status({**world.st, "alive": False})
        state.set_status(world.status())
        state.set_inventory(world.inventory())

    def assert_transfer(self, world, operation, items):
        batches = [call for name, call in world.calls if name == "window_act"]
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0]["target"]["pos"], list(CHEST))
        rows = batches[0]["ops"]
        self.assertCountEqual([(row["op"], row["item"], row["count"]) for row in rows],
                              [(operation, item, count) for item, count in items.items()])

    def test_dispatch_requires_observed_local_stance_and_rechecks_chest_before_open(self):
        world, ex, state, memo = self.scene(TOOL_BAG)
        self.assertNotEqual(self.camp_mode(state), "deposit_restart")
        world.st["pos"] = [-16.5, 64.0, 0.5]
        world.blocks[(-17, 63, 0)] = "grass_block"
        state.set_status(world.status())
        self.assertNotEqual(self.camp_mode(state, observe=ex), "deposit_restart")

        world.st["pos"] = [0.5, 64.0, 0.5]
        state.set_status(world.status())
        self.camp_skill(ex, state, "deposit_restart")
        self.assertEqual(ex.acts, [])  # Proof is read-only; it never opens or walks to the chest.
        world.st["pos"] = [-0.5, 64.0, 0.5]
        state.set_status(world.status())
        self.assertNotEqual(self.camp_mode(state), "deposit_restart")
        skill = self.camp_skill(ex, state, "deposit_restart")
        world.blocks[(1, 65, 0)] = "stone"
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.items, TOOL_BAG)
        self.assertEqual(world.containers[CHEST], {})
        self.assertFalse(memo.get_camp().get("restart_kit"))

    def test_one_wooden_pick_is_stocked_and_only_later_pick_loss_unlocks_it(self):
        world, ex, state, memo = self.scene(TOOL_BAG)
        deposit = self.camp_skill(ex, state, "deposit_restart")
        reason, params = type(deposit).menu_entry(state)
        self.assertEqual(reason, "")
        self.assertNotIn("deposit_restart", params["mode"].choices)
        drive(deposit, ex, state)
        tool = {"wooden_pickaxe": 1}
        self.assert_transfer(world, "put", tool)
        self.assertEqual(world.containers[CHEST], tool)
        self.assertEqual(world.items, {"stone_pickaxe": 2})
        self.assertEqual(ex.acts, ["window/view", "window/act", "window/view"])
        kit = memo.get_camp()["restart_kit"]
        self.assertEqual((kit["cell"], kit["items"]), (list(CHEST), tool))
        stocked_at = kit["stocked_at"]
        ex.acts.clear()
        world.calls.clear()

        world.items.clear()
        state.set_inventory(world.inventory())
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")
        memo.record_death((3, 55, 1), lost_items={"stone_pickaxe": 2}, now=stocked_at + 1)
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")  # No runtime death epoch.
        self.respawn(world, state)
        memo.record_death((3, 55, 1), lost_items={"stone_pickaxe": 2}, now=stocked_at - 1)
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")
        memo.record_death((3, 55, 1), lost_items={"dirt": 2}, now=stocked_at + 1)
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")
        memo.record_death((3, 55, 1), lost_items={"iron_pickaxe": 1}, now=stocked_at + 1)
        world.items.update(tool)
        state.set_inventory(world.inventory())
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")  # Still has a pick.
        world.items.clear()
        state.set_inventory(world.inventory())
        state.invalidate_inventory()
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")  # Stale inventory.
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.containers[CHEST], tool)

        state.set_inventory(world.inventory())
        drive(self.camp_skill(ex, state, "withdraw"), ex, state)
        self.assert_transfer(world, "take", tool)
        self.assertEqual(ex.acts, ["window/view", "window/act", "window/view"])
        self.assertEqual(world.items, tool)
        self.assertEqual(state.count("wooden_pickaxe"), 1)
        self.assertEqual(world.containers[CHEST], {})
        self.assertFalse(memo.get_camp().get("restart_kit"))

    def test_extra_stone_pick_stocks_only_one_and_does_not_count_as_nether_backup(self):
        world, ex, state, memo = self.scene({"stone_pickaxe": 3, "wooden_pickaxe": 1})
        drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
        self.assert_transfer(world, "put", {"stone_pickaxe": 1})
        self.assertEqual(world.containers[CHEST], {"stone_pickaxe": 1})
        self.assertEqual(world.items, TOOL_BAG)  # Still eligible to donate wood if the cap were missing.
        self.assertNotEqual(self.camp_mode(state, observe=ex), "deposit_restart")
        self.assertFalse(memo.camp_has_recovery_kit())
        world.containers[CHEST]["stone_pickaxe"] += 1
        memo.update_camp_stored(world.containers[CHEST], role="kit")
        self.assertTrue(memo.camp_has_recovery_kit())

    def test_replacing_primary_does_not_reassign_restart_gear_as_routine_stock(self):
        _, ex, state, memo = self.scene(TOOL_BAG)
        drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
        memo.set_camp(CHEST, chests={"kit": BULK})
        self.assertFalse(memo.get_camp().get("restart_kit"))
        self.assertFalse(memo.camp_has_recovery_kit())


    def test_recipe_recovery_with_proven_table_or_matching_planks(self):
        for table in (True, False):
            with self.subTest(table=table):
                planks = {} if table else {"birch_planks": 4}
                pack = {**RECIPE, **planks}
                world, ex, state, memo = self.scene({**MATERIAL_BAG, **planks}, table=table)
                drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
                self.assert_transfer(world, "put", pack)
                self.assertEqual(world.containers[CHEST], pack)
                self.assertEqual(world.items, {"stone_pickaxe": 1, "cobblestone": 3, "stick": 2, "oak_log": 10})
                self.assertEqual(ex.acts, ["window/view", "window/act", "window/view"])
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "memo.json"
                    memo.save_checkpoint(path)
                    loaded = WorldResourceMemo()
                    self.assertTrue(loaded.load_checkpoint(path))
                    self.assertEqual(loaded.get_camp()["restart_kit"], memo.get_camp()["restart_kit"])

                self.respawn(world, state)
                memo.record_death((3, 55, 1), lost_items={"stone_pickaxe": 1})
                ex.acts.clear()
                world.calls.clear()
                recovery = self.camp_skill(ex, state, "withdraw")
                drive(recovery, ex, state)
                self.assert_transfer(world, "take", pack)
                self.assertEqual(recovery.verify_done(state, {}), "")
                self.assertEqual(world.inventory()["items"], [
                    {"name": "stone_pickaxe", "count": 1, "slot": 0, "durability": [131, 131]},
                ])
                self.assertEqual(world.containers[CHEST], {})
                self.assertFalse(memo.get_camp().get("restart_kit"))
                craft_actions = [call["item"] for name, call in world.calls if name == "craft"]
                self.assertEqual(craft_actions, ["stone_pickaxe"] if table else ["crafting_table", "stone_pickaxe"])
                self.assertNotIn("move_to", ex.acts)
                self.assertEqual(ex.acts.count("place"), int(not table))
                if not table:
                    placed = next(call for name, call in world.calls if name == "place")
                    self.assertEqual(world.blocks[tuple(placed["pos"])], "crafting_table")

    def test_spare_pre_mine_wood_and_same_plank_budget(self):
        for bag, table in (
            ({"stone_pickaxe": 1, "wooden_pickaxe": 1}, True),
            ({**MATERIAL_BAG, "cobblestone": 3}, True),
            (MATERIAL_BAG, False),  # Camp memo alone cannot stand in for a table.
            ({**MATERIAL_BAG, "oak_planks": 2, "birch_planks": 2}, False),
            ({**MATERIAL_BAG, "oak_log": 9, "oak_planks": 4}, False),
        ):
            with self.subTest(bag=bag, table=table):
                world, ex, state, _ = self.scene(bag, table=table)
                self.assertNotEqual(self.camp_mode(state, observe=ex), "deposit_restart")
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.items, bag)
                self.assertEqual(world.containers[CHEST], {})

    def test_pick_reservation_blocks_dispatch_and_new_reservation_blocks_transfer(self):
        world, ex, state, memo = self.scene(TOOL_BAG)
        book = ReservationBook()
        bind_reservation_book(state, book)
        self.assertTrue(book.reserve_plan(state, "active", [("wooden_pickaxe", 1, "borrow")]))
        self.assertNotEqual(self.camp_mode(state, observe=ex), "deposit_restart")
        book.release("active")
        skill = self.camp_skill(ex, state, "deposit_restart")
        self.assertTrue(book.reserve_plan(state, "active", [("wooden_pickaxe", 1, "borrow")]))
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertNotIn("window/act", ex.acts)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(world.items, TOOL_BAG)
        self.assertEqual(world.containers[CHEST], {})
        self.assertFalse(memo.get_camp().get("restart_kit"))

    def test_insufficient_chest_space_does_not_start_a_partial_deposit(self):
        for occupied in (26, 27):
            with self.subTest(occupied=occupied):
                stock = {"dirt": occupied * 64}
                world, ex, state, memo = self.scene(MATERIAL_BAG, stock=stock)
                with self.assertRaises(Replan):
                    drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
                self.assertEqual(ex.acts, ["window/view"])
                self.assertEqual(world.items, MATERIAL_BAG)
                self.assertEqual(world.containers[CHEST], stock)
                self.assertFalse(memo.get_camp().get("restart_kit"))
                self.assertNotEqual(self.camp_mode(state, observe=ex), "deposit_restart")

    def test_one_remaining_slot_still_allows_ordinary_deposit_after_restart_skips(self):
        world, ex, state, _ = self.scene({**MATERIAL_BAG, "diamond": 2}, stock={"dirt": 26 * 64})
        with self.assertRaises(Replan):
            drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
        drive(self.camp_skill(ex, state, "deposit"), ex, state)
        self.assertEqual(world.containers, {CHEST: {"dirt": 26 * 64, "diamond": 2}})
        self.assertEqual(world.items, MATERIAL_BAG)


    def test_routine_withdrawal_takes_ordinary_counts_from_each_correct_chest(self):
        world, ex, state, memo = self.scene({**MATERIAL_BAG, "stone_sword": 1})
        world.blocks[BULK] = "chest"
        world.containers[BULK] = {}
        memo.set_camp(CHEST, chests={"bulk": BULK})
        memo.update_camp_stored({}, role="bulk")
        drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
        world.containers[CHEST]["cobblestone"] += 2
        world.containers[BULK]["cobblestone"] = 1
        memo.update_camp_stored(world.containers[CHEST], role="kit")
        memo.update_camp_stored(world.containers[BULK], role="bulk")
        del world.items["stone_pickaxe"], world.items["cobblestone"]
        state.set_inventory(world.inventory())
        world.calls.clear()
        drive(self.camp_skill(ex, state, "withdraw"), ex, state)
        self.assertEqual(state.count("cobblestone"), 3)
        self.assertEqual(world.containers, {CHEST: RECIPE, BULK: {}})
        self.assertEqual(memo.get_camp()["restart_kit"]["items"], RECIPE)
        self.assertCountEqual([
            (tuple(call["target"]["pos"]), row["op"], row["item"], row["count"])
            for name, call in world.calls if name == "window_act" for row in call["ops"]
        ], [(CHEST, "take", "cobblestone", 2), (BULK, "take", "cobblestone", 1)])

    def test_partial_take_tags_only_remaining_stock_and_closes_same_death(self):
        world, ex, state, memo = self.scene(MATERIAL_BAG, world_type=PartialTakeWorld)
        drive(self.camp_skill(ex, state, "deposit_restart"), ex, state)
        self.respawn(world, state)
        death = memo.record_death((3, 55, 1), lost_items={"stone_pickaxe": 1})
        ex.acts.clear()
        with self.assertRaises(Replan):
            drive(self.camp_skill(ex, state, "withdraw"), ex, state)
        remaining = world.containers[CHEST]
        self.assertEqual(len(remaining), 1)
        self.assertEqual(len(world.items), 1)
        self.assertEqual({**remaining, **world.items}, RECIPE)
        self.assertNotIn("craft", ex.acts)
        kit = memo.get_camp()["restart_kit"]
        self.assertEqual(kit["items"], remaining)
        self.assertGreater(kit["stocked_at"], death["recorded_at"])
        state.set_inventory(world.inventory())
        self.assertNotEqual(self.camp_mode(state, observe=ex), "withdraw")

    def test_mine_night_and_nether_are_not_restart_deposit_sites(self):
        for gate in ("mine", "night", "nether"):
            with self.subTest(gate=gate):
                world, ex, state, memo = self.scene(
                    TOOL_BAG, dim="the_nether" if gate == "nether" else "overworld", night=gate == "night",
                )
                if gate == "mine":
                    memo.set_mine_shaft((0, 65, -1), heading=(0, 1), lowest_pos=(0, 64, 0))
                    world.blocks.update({(x, 67, z): "stone" for x in range(-2, 3) for z in range(-2, 3)})
                self.assertNotEqual(self.camp_mode(state, observe=ex), "deposit_restart")
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.items, TOOL_BAG)
                self.assertEqual(world.containers[CHEST], {})
