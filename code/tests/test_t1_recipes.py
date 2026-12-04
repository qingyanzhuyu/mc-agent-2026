"""T1 合成脚本的显式动作回执与库存证据夹具。"""
from __future__ import annotations

import unittest
from collections import deque
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import KNOWN_TABLES, CraftGear, _craft_with_space, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.mining import try_craft_spare_stone_pick
from mcagent.skills.recipes import _table_position, craft_recipe, craft_table_cooling
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for


class CraftWorld(GridWorld):
    def __init__(self, *, items, tables=(), crafts=(), moves=()):
        super().__init__(items=items, blocks={tuple(pos): "crafting_table" for pos in tables})
        self.crafts = deque(crafts)
        self.moves = deque(moves)

    def find_blocks(self, types, radius, limit):
        assert types == ["crafting_table"]
        self.calls.append(("find_blocks", {"radius": radius, "limit": limit}))
        return {"blocks": [{"name": name, "pos": list(pos)} for pos, name in self.blocks.items() if name in types]}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, *, stop_on=None):
        self.calls.append(("move_to", {"pos": pos, "rng": rng}))
        observed = self.moves.popleft()
        if isinstance(observed, ApiError):
            raise observed
        self.st["pos"] = list(observed)
        return {"pos": list(pos)}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        result, changes = self.crafts.popleft()
        for name, delta in changes.items():
            self.items[name] = self.items.get(name, 0) + delta
        if isinstance(result, ApiError):
            raise result
        return result


class FullCraftWorld(CraftWorld):
    """Inject pickups just before a craft request or immediately after a drop."""

    def __init__(self, items, *, craft_pickups=(), drop_pickups=()):
        stacks = sum((count + 63) // 64 for count in items.values())
        super().__init__(
            items={**items, "moss_block": (36 - stacks) * 64},
            crafts=[({"gained": 1}, {"crafting_table": 1, "oak_planks": -4})],
        )
        self.craft_pickups = deque(craft_pickups)
        self.drop_pickups = deque(drop_pickups)

    def inventory(self, timeout=10):
        rows = [
            {"name": name, "count": min(64, count - offset)}
            for name, count in self.items.items() for offset in range(0, count, 64)
        ]
        return {"items": [dict(row, slot=i) for i, row in enumerate(rows)], "empty_slots": 36 - len(rows)}

    def _pickup(self, pickups):
        if pickups:
            for name, count in pickups.popleft().items():
                self.items[name] = self.items.get(name, 0) + count

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        receipt = {"inventory": {name: count for name, count in self.items.items() if count}}
        self._pickup(self.drop_pickups)
        return receipt

    def craft(self, item, count=1, *, stop_on=None):
        self._pickup(self.craft_pickups)
        if not self.inventory()["empty_slots"]:
            self.calls.append(("craft", {"item": item, "count": count}))
            raise ApiError("inventory_full", "bag full", {"gained": 0, "empty_slots": 0})
        return super().craft(item, count, stop_on=stop_on)


class CraftSlotRecoveryTests(unittest.TestCase):
    def test_mine_buffers_one_pickup_before_first_craft_in_both_paths(self):
        for run in (craft_recipe, _craft_with_space):
            with self.subTest(run=run.__name__):
                world = FullCraftWorld(
                    {"oak_planks": 5, "diorite": 1, "cobblestone": 320},
                    craft_pickups=[{"granite": 1}],
                )
                world.st["pos"] = [2.5, 62, 0.5]
                ex, state = world.session()
                memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0))

                drive(run(ex, state, "crafting_table"), ex)

                self.assertEqual(ex.acts, ["drop", "drop", "craft"])
                self.assertEqual(world.items["crafting_table"], 1)
                self.assertEqual(world.items["cobblestone"], 256)

    def test_inventory_full_retries_with_two_slots_and_defers_refilled_junk(self):
        world = FullCraftWorld(
            {"oak_planks": 5, "diorite": 1, "dirt": 128, "cobblestone": 320},
            craft_pickups=[{"granite": 1}, {"andesite": 1}],
        )
        ex, state = world.session()

        steps = drive(craft_recipe(ex, state, "crafting_table", empty_retries=0), ex)

        self.assertEqual(ex.acts, ["drop", "craft", "drop", "drop", "craft"])
        self.assertEqual([s["item"] for s in steps if s["op"] == "drop"], ["diorite", "dirt", "cobblestone"])
        self.assertEqual(steps[1]["error_code"], "inventory_full")
        self.assertEqual((world.items["crafting_table"], world.items["granite"]), (1, 1))

    def test_refill_without_net_slot_progress_stops_before_another_craft(self):
        world = FullCraftWorld(
            {"oak_planks": 5, "diorite": 1, "dirt": 128, "cobblestone": 320},
            craft_pickups=[{"granite": 1}],
            drop_pickups=[{}, {"dirt": 64}],
        )
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "inventory_full.*未能安全腾出空槽"):
            drive(craft_recipe(ex, state, "crafting_table"), ex)

        self.assertEqual(ex.acts, ["drop", "craft", "drop"])
        self.assertEqual(world.inventory()["empty_slots"], 0)
        self.assertEqual(world.items["cobblestone"], 320)

    def test_slot_clearing_opt_out_survives_inventory_full(self):
        for opts in ({"allow_slot_clear": False}, {"guard_nonstackable_output": True}):
            with self.subTest(**opts):
                world = FullCraftWorld({"oak_planks": 5, "cobblestone": 320}, craft_pickups=[{"granite": 1}])
                world.items["moss_block"] -= 64
                ex, state = world.session()

                with self.assertRaisesRegex(Replan, "inventory_full"):
                    drive(craft_recipe(ex, state, "crafting_table", **opts), ex)

                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(world.items["cobblestone"], 320)

    def test_repeated_refills_cannot_exceed_two_clear_rounds(self):
        world = FullCraftWorld(
            {"oak_planks": 4, "cobblestone": 640},
            craft_pickups=[{}, {"moss_block": 128}, {"moss_block": 128}],
        )
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "inventory_full"):
            drive(craft_recipe(ex, state, "crafting_table"), ex)

        self.assertEqual(ex.acts, ["craft", "drop", "drop", "craft", "drop", "drop", "craft"])
        self.assertEqual(world.items["oak_planks"], 4)


class CraftRecipeTests(unittest.TestCase):
    def run_recipe(self, world, item, *, goal_qty=1):
        ex, state = world.session()
        outcome = {}

        def capture_result():
            outcome.update((yield from craft_recipe(ex, state, item, goal_qty=goal_qty)))

        return drive(capture_result(), ex), outcome

    def test_batches_use_one_request_each_and_record_actual_inventory_delta(self):
        arrows = {"arrow": 4, "flint": -1, "stick": -1, "feather": -1}
        world = CraftWorld(
            items={"arrow": 1, "flint": 2, "stick": 2, "feather": 2},
            tables=[(2, 64, 0)],
            crafts=[({"gained": 1}, arrows), ({"gained": 99}, arrows)],
        )

        steps, result = self.run_recipe(world, "minecraft:arrow", goal_qty=6)

        self.assertEqual([s["op"] for s in steps], ["craft", "craft"])
        self.assertEqual([args["count"] for name, args in world.calls if name == "craft"], [1, 1])
        self.assertEqual(result, {"item": "arrow", "before": 1, "after": 9, "gained": 8,
                                  "consumed": {"flint": 2, "stick": 2, "feather": 2}})

    def test_already_owned_product_skips_table_and_spending(self):
        world = CraftWorld(items={"iron_boots": 1})

        steps, result = self.run_recipe(world, "iron_boots")

        self.assertEqual(steps, [])
        self.assertEqual(world.calls, [])
        self.assertEqual((result["before"], result["after"], result["gained"], result["consumed"]), (1, 1, 0, {}))

    def test_keyword_goal_qty_counts_product_already_held(self):
        world = CraftWorld(items={"shears": 1, "iron_ingot": 2},
                           crafts=[({}, {"shears": 1, "iron_ingot": -2})])

        steps, result = self.run_recipe(world, "shears", goal_qty=2)

        self.assertEqual([step["op"] for step in steps], ["craft"])
        self.assertEqual((result["before"], result["after"], result["gained"]), (1, 2, 1))

    def test_goal_qty_is_keyword_only_and_count_is_not_accepted(self):
        ex, state = CraftWorld(items={}).session()
        for extra_args, kwargs in (((2,), {}), ((), {"count": 2})):
            with self.subTest(extra_args=extra_args, kwargs=kwargs):
                with self.assertRaises(TypeError):
                    craft_recipe(ex, state, "shears", *extra_args, **kwargs)

    def test_total_recipe_materials_are_checked_before_any_action(self):
        world = CraftWorld(items={"diamond": 7}, tables=[(1, 64, 0)])

        with self.assertRaisesRegex(Replan, "diamond ×4"):
            self.run_recipe(world, "diamond_boots", goal_qty=2)

        self.assertEqual(world.calls, [])

    def test_table_requirement_distinguishes_no_local_site_from_no_station_or_supplies(self):
        items = {"iron_ingot": 3, "stick": 2}
        world = CraftWorld(items={**items, "crafting_table": 1})
        with self.assertRaises(TempStationUnavailable) as caught:
            self.run_recipe(world, "iron_pickaxe")

        self.assertFalse(caught.exception.missing_supplies)
        self.assertEqual(world.items, {**items, "crafting_table": 1})
        self.assertEqual([name for name, _ in world.calls], ["find_blocks"] * 2)

        world = CraftWorld(items=items)
        with self.assertRaises(EnvBlocked) as caught:
            self.run_recipe(world, "iron_pickaxe")

        self.assertEqual(caught.exception.missing_predicate, "station_ready:crafting_table")
        self.assertIn("半径 16 格", caught.exception.searched_volume)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual([name for name, _ in world.calls], ["find_blocks"] * 2)

    def test_no_craft_until_real_position_enters_reach_after_failed_and_false_moves(self):
        world = CraftWorld(
            items={"iron_ingot": 3, "stick": 2},
            tables=[(4, 64, 0), (6, 64, 0), (8, 64, 0)],
            moves=[ApiError("path_not_found", "夹具拒绝"), (0.5, 64, 0.5), (7, 64, 0)],
            crafts=[({"gained": 1}, {"iron_pickaxe": 1, "iron_ingot": -3, "stick": -2})],
        )

        steps, result = self.run_recipe(world, "iron_pickaxe")

        self.assertEqual([s["op"] for s in steps], ["move_to", "move_to", "move_to", "craft"])
        self.assertEqual([s.get("pos") for s in steps[:3]], [[4, 64, 0], [6, 64, 0], [8, 64, 0]])
        self.assertEqual(steps[0]["error_code"], "path_not_found")
        self.assertEqual(result["after"], 1)

    def test_success_receipt_without_inventory_gain_fails(self):
        world = CraftWorld(items={"iron_ingot": 2}, crafts=[({"gained": 1}, {})])

        with self.assertRaisesRegex(Replan, "背包仅增加 0 件"):
            self.run_recipe(world, "shears")

        self.assertEqual([name for name, _ in world.calls], ["craft"])

    def test_vanilla_plank_group_accepts_a_mix_and_needs_no_table(self):
        world = CraftWorld(items={"pale_oak_planks": 1, "cherry_planks": 1}, crafts=[(
            {"gained": 4}, {"pale_oak_planks": -1, "cherry_planks": -1, "stick": 4},
        )])

        steps, result = self.run_recipe(world, "stick")

        self.assertEqual([s["op"] for s in steps], ["craft"])
        self.assertEqual(result["consumed"], {"pale_oak_planks": 1, "cherry_planks": 1})

    def test_bamboo_stick_alternative_has_its_own_batch_yield(self):
        world = CraftWorld(items={"bamboo": 2}, crafts=[({}, {"bamboo": -2, "stick": 1})])

        _, result = self.run_recipe(world, "stick")

        self.assertEqual((result["gained"], result["consumed"]), (1, {"bamboo": 2}))

    def test_bed_wool_is_color_specific(self):
        world = CraftWorld(items={"white_wool": 2, "red_wool": 1, "oak_planks": 3})

        with self.assertRaisesRegex(Replan, "white_wool ×3"):
            self.run_recipe(world, "white_bed")

        self.assertEqual(world.calls, [])

    def test_abandoned_generator_does_not_issue_next_craft(self):
        world = CraftWorld(items={"iron_ingot": 4}, crafts=[({}, {"shears": 1, "iron_ingot": -2})])
        ex, state = world.session()
        flow = craft_recipe(ex, state, "shears", goal_qty=2)

        self.assertEqual(next(flow)["op"], "craft")
        flow.close()

        self.assertEqual([name for name, _ in world.calls], ["craft"])
        self.assertEqual(world.items["shears"], 1)

    def test_inventory_full_and_no_window_and_stalled_table_move(self):
        world_full = CraftWorld(
            items={"iron_ingot": 2},
            crafts=[(ApiError("inventory_full", "bag full", {"gained": 0, "empty_slots": 0}), {})],
        )
        with self.assertRaisesRegex(Replan, "inventory_full"):
            self.run_recipe(world_full, "shears")

        world_partial_enough = CraftWorld(
            items={"arrow": 3, "flint": 1, "stick": 1, "feather": 1},
            tables=[(2, 64, 0)],
            crafts=[(
                ApiError("inventory_full", "partial fit", {"gained": 1, "empty_slots": 0}),
                {"arrow": 1, "flint": -1, "stick": -1, "feather": -1},
            )],
        )
        steps, result = self.run_recipe(world_partial_enough, "arrow", goal_qty=4)
        self.assertEqual(result["after"], 4)
        self.assertTrue(steps[0]["result"]["inventory_full"])

        world_no_win = CraftWorld(
            items={"iron_ingot": 3, "stick": 2},
            tables=[(4, 64, 0), (6, 64, 0)],
            moves=[ApiError("stalled", "blocked"), (5, 64, 0)],
            crafts=[(ApiError("no_window", "table did not open", {"table": [6, 64, 0], "eye_dist": 4.8}), {})],
        )
        with self.assertRaisesRegex(Replan, "no_window"):
            self.run_recipe(world_no_win, "iron_pickaxe")

    def test_no_window_cools_explicit_table_and_selects_backup(self):
        table, backup = (1, 64, 0), (0, 64, 2)
        self.addCleanup(KNOWN_TABLES.__setitem__, slice(None), KNOWN_TABLES[:])
        for reported in (None, (0, 64, -2)):
            with self.subTest(reported=reported):
                tables = [table, backup]
                extra = {"eye_dist": 1.5}
                if reported is not None:
                    tables.append(reported)
                    extra["table"] = list(reported)
                KNOWN_TABLES[:] = tables
                world = CraftWorld(
                    items={"copper_ingot": 3, "stick": 2},
                    tables=tables,
                    crafts=[(ApiError("no_window", "server ignored the click", extra), {}),
                            ({"gained": 1}, {"copper_pickaxe": 1, "copper_ingot": -3, "stick": -2})],
                )
                ex, state = world.session()

                with self.assertRaisesRegex(Replan, "no_window"):
                    drive(craft_recipe(ex, state, "copper_pickaxe", table_pos=table), ex)
                self.assertTrue(craft_table_cooling(state, table))
                self.assertNotIn(table, KNOWN_TABLES)
                if reported is not None:
                    self.assertTrue(craft_table_cooling(state, reported))
                    self.assertNotIn(reported, KNOWN_TABLES)
                self.assertIn(backup, KNOWN_TABLES)

                with self.assertRaises(EnvBlocked):
                    drive(craft_recipe(ex, state, "copper_pickaxe", table_pos=table), ex)
                self.assertEqual(ex.acts, ["craft"])

                def choose_and_craft():
                    chosen = yield from _table_position(ex, state)
                    self.assertEqual(tuple(chosen), backup)
                    yield from craft_recipe(ex, state, "copper_pickaxe", table_pos=chosen)

                drive(choose_and_craft(), ex)
                self.assertEqual(state.count("copper_pickaxe"), 1)

    def test_inventory_craft_no_window_does_not_cool_a_table(self):
        table = (1, 64, 0)
        world = CraftWorld(
            items={"iron_ingot": 2},
            tables=[table],
            crafts=[(ApiError("no_window", "window did not open", {"table": list(table)}), {})],
        )
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "no_window"):
            drive(craft_recipe(ex, state, "shears", table_pos=table), ex)
        self.assertFalse(craft_table_cooling(state, table))


class EmptyCraftRecoveryTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.sleep = self.enterContext(patch("mcagent.skills.recipes.time.sleep"))

    def test_both_paths_retry_stick_without_debit(self):
        for starter in (True, False):
            with self.subTest(starter=starter):
                world = CraftWorld(
                    items={"oak_planks": 2},
                    crafts=[({"gained": 0}, {}), ({"gained": 4}, {"oak_planks": -2, "stick": 4})],
                )
                ex, state = world.session()
                outcome = {}

                def make_sticks():
                    if starter:
                        yield from _craft_with_space(ex, state, "stick")
                    else:
                        outcome.update((yield from craft_recipe(ex, state, "stick", goal_qty=2)))

                steps = drive(make_sticks(), ex)
                self.assertEqual([step["retry"] for step in steps], [0, 1])
                self.assertEqual(world.calls, [("craft", {"item": "stick", "count": 1})] * 2)
                self.assertEqual((state.count("stick"), state.count("oak_planks")), (4, 0))
                if not starter:
                    self.assertEqual(outcome["consumed"], {"oak_planks": 2})

    def test_stick_does_not_retry_after_partial_or_full_debit(self):
        for starter in (True, False):
            for planks, debit in ((2, 1), (4, 2), (4, 1)):
                with self.subTest(starter=starter, planks=planks, debit=debit):
                    world = CraftWorld(
                        items={"oak_planks": planks},
                        crafts=[({"gained": 0}, {"oak_planks": -debit})],
                    )
                    ex, state = world.session()
                    flow = (_craft_with_space(ex, state, "stick") if starter else craft_recipe(ex, state, "stick"))
                    with self.assertRaisesRegex(Replan, "gained=0.*材料减少"):
                        drive(flow, ex)
                    self.assertEqual(ex.acts, ["craft"])
                    self.assertEqual(state.count("oak_planks"), planks - debit)

    def test_craft_gear_keeps_new_table_until_pickaxe_is_confirmed(self):
        for item, materials in (
            ("wooden_pickaxe", {"oak_planks": 3, "stick": 2}),
            ("stone_pickaxe", {"cobblestone": 3, "stick": 2}),
        ):
            with self.subTest(item=item):
                world = CraftWorld(
                    items={**materials, "crafting_table": 1, "stone_axe": 1},
                    crafts=[
                        ({"gained": 0}, {}),
                        ({"gained": 0}, {}),
                        ({"gained": 1}, {item: 1, **{name: -qty for name, qty in materials.items()}}),
                    ],
                )
                world.passive_dig_drops = frozenset({"crafting_table"})
                world.st["pos"] = [40.5, 64, 0.5]
                world.blocks[(40, 63, 0)] = "grass_block"
                world.blocks[(41, 63, 0)] = "grass_block"
                ex, state = world.session()
                memo_for(state).set_spawn([0, 64, 0])
                steps = drive(CraftGear(item=item), ex, state)
                self.assertEqual([step["op"] for step in steps], ["place", "craft", "craft", "craft", "dig"])
                self.assertEqual([step["retry"] for step in steps[1:4]], [0, 1, 2])
                self.assertEqual(state.count(item), 1)
                self.assertEqual(state.count("crafting_table"), 1)

    def test_recipe_retry_counts_reset_after_each_successful_batch(self):
        batch = {"iron_boots": 1, "iron_ingot": -4}
        world = CraftWorld(
            items={"iron_ingot": 8},
            tables=[(2, 64, 0)],
            crafts=[({"gained": 0}, {}), ({"gained": 1}, batch), ({"gained": 1}, batch)],
        )
        ex, state = world.session()
        steps = drive(craft_recipe(ex, state, "iron_boots", goal_qty=2), ex)
        self.assertEqual([step["op"] for step in steps], ["craft", "craft", "craft"])
        self.assertEqual([step["retry"] for step in steps], [0, 1, 0])
        self.assertEqual(state.count("iron_boots"), 2)
        self.assertEqual(state.count("iron_ingot"), 0)

    def test_both_paths_stop_after_two_retries(self):
        for starter in (True, False):
            with self.subTest(starter=starter):
                item = "stone_pickaxe" if starter else "iron_pickaxe"
                pos = (1, 64, 0)
                world = CraftWorld(
                    items={"crafting_table": 1, "cobblestone": 3, "iron_ingot": 3, "stick": 2},
                    tables=[] if starter else [pos],
                    crafts=[({"gained": 0}, {})] * 3,
                )
                world.blocks[(0, 63, 0)] = "grass_block"
                world.blocks[(1, 63, 0)] = "grass_block"
                ex, state = world.session()
                flow = CraftGear(item=item) if starter else craft_recipe(ex, state, item)
                with self.assertRaises(Replan):
                    drive(flow, ex, state)
                expected = ["place", "craft", "craft", "craft", "dig"] if starter else ["craft"] * 3
                self.assertEqual(ex.acts, expected)
                self.assertEqual(world.blocks.get(pos), None if starter else "crafting_table")
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual((state.count("cobblestone"), state.count("iron_ingot"), state.count("stick")),
                                 (3, 3, 2))

    def test_both_paths_stop_if_materials_were_spent_or_table_was_lost(self):
        for starter in (True, False):
            for reason in ("spent", "removed", "out_of_reach"):
                with self.subTest(starter=starter, reason=reason):
                    table = (2, 64, 0)
                    item = "stone_pickaxe" if starter else "iron_pickaxe"
                    material = "cobblestone" if starter else "iron_ingot"
                    world = CraftWorld(
                        items={material: 6, "stick": 4},
                        tables=[table],
                        crafts=[({"gained": 0}, {material: -3} if reason == "spent" else {})],
                    )
                    ex, state = world.session()
                    flow = (_craft_with_space(ex, state, item, table_pos=list(table)) if starter
                            else craft_recipe(ex, state, item, table_pos=table))

                    def lose_prerequisite():
                        yield next(flow)
                        if reason == "removed":
                            world.blocks.pop(table)
                        elif reason == "out_of_reach":
                            world.st["pos"] = [20.5, 64, 0.5]
                        yield from flow

                    with self.assertRaises(Replan):
                        drive(lose_prerequisite(), ex)
                    self.assertEqual(ex.acts, ["craft"])

    def test_both_paths_accept_product_that_arrives_during_backoff(self):
        for starter in (True, False):
            with self.subTest(starter=starter):
                world = CraftWorld(items={"oak_log": 1}, crafts=[({"gained": 0}, {})])
                ex, state = world.session()
                elapsed = 0.0

                def sync_slots(delay):
                    nonlocal elapsed
                    elapsed += delay
                    if elapsed >= 0.25:
                        world.items.update(oak_log=0, oak_planks=4)

                self.sleep.side_effect = sync_slots
                flow = (_craft_with_space(ex, state, "oak_planks") if starter
                        else craft_recipe(ex, state, "oak_planks"))
                steps = drive(flow, ex)
                self.assertEqual([step["op"] for step in steps], ["craft"])
                self.assertEqual(state.count("oak_planks"), 4)


class CraftWindowTimeoutTests(unittest.TestCase):
    _SLOT_TIMEOUT = "Event updateSlot:0 did not fire within timeout of 20000ms"

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_backoff_is_shared_by_window_not_recipe_and_expires(self):
        world = CraftWorld(
            items={"oak_log": 2, "oak_planks": 5, "stick": 4},
            tables=[(2, 64, 0)],
            crafts=[
                (ApiError("window_timeout", self._SLOT_TIMEOUT), {}),
                ({"gained": 1}, {"wooden_pickaxe": 1, "oak_planks": -3, "stick": -2}),
                ({"gained": 4}, {"oak_planks": 4, "oak_log": -1}),
            ],
        )
        now = 100.0
        ex, state = world.session()
        KNOWN_TABLES.append((2, 64, 0))
        with patch("mcagent.skills.recipes.time.monotonic", side_effect=lambda: now), patch("time.sleep"):
            with self.assertRaisesRegex(Replan, "updateSlot:0"):
                drive(craft_recipe(ex, state, "oak_planks", goal_qty=9), ex)
            self.assertTrue(CraftGear(item="wooden_pickaxe").can_start(state))
            self.assertTrue(PlantSeed().can_start(state))  # 现有木板木棍够用，无需 2×2
            for now in (101.0, 120.0):
                with self.assertRaisesRegex(Replan, "退避"):
                    drive(_craft_with_space(ex, state, "stick"), ex)
            drive(_craft_with_space(ex, state, "wooden_pickaxe", table_pos=[2, 64, 0]), ex)
            with self.assertRaisesRegex(Replan, "退避"):
                drive(_craft_with_space(ex, state, "oak_planks"), ex)
            now = 131.0
            drive(_craft_with_space(ex, state, "oak_planks"), ex)

        self.assertEqual([args["item"] for op, args in world.calls if op == "craft"],
                         ["oak_planks", "wooden_pickaxe", "oak_planks"])
        self.assertEqual((state.count("wooden_pickaxe"), state.count("oak_log")), (1, 1))

    def test_both_goals_wait_for_the_failed_window_when_the_station_is_unknown(self):
        for failed_item, items in (
            ("oak_planks", {"oak_log": 3}),
            ("wooden_hoe", {"oak_planks": 5, "stick": 4}),
        ):
            with self.subTest(failed_item=failed_item):
                world = CraftWorld(
                    items={**items, "wheat_seeds": 1},
                    tables=[(2, 64, 0)],
                    crafts=[(ApiError("window_timeout", self._SLOT_TIMEOUT), {}),
                            ({"gained": 1}, {"wooden_pickaxe": 1, "oak_planks": -3, "stick": -2})],
                )
                ex, state = world.session()
                pickaxe = CraftGear(item="wooden_pickaxe")
                plant = PlantSeed()
                now = 100.0
                with patch("mcagent.skills.recipes.time.monotonic", side_effect=lambda: now), patch("time.sleep"):
                    self.assertTrue(pickaxe.can_start(state))
                    self.assertTrue(plant.can_start(state))
                    with self.assertRaisesRegex(Replan, "未观测到扣料或产出"):
                        flow = (_craft_with_space(ex, state, failed_item)
                                if failed_item == "wooden_hoe" else craft_recipe(ex, state, failed_item))
                        drive(flow, ex)
                    self.assertFalse(pickaxe.can_start(state))
                    self.assertFalse(plant.can_start(state))
                    if failed_item == "oak_planks":
                        for skill in (CraftGear, PlantSeed):
                            self.assertIn("2×2 槽位确认故障退避", skill.blocked(state))
                    state.set_inventory({"items": [{"name": "nether_wart", "count": 1}]})
                    self.assertTrue(plant.can_start(state))  # 不需要锄头的路线不被暂停
                    state.set_inventory(world.inventory())
                    now = 131.0
                    self.assertTrue(pickaxe.can_start(state))
                    self.assertTrue(plant.can_start(state))
                    if failed_item == "wooden_hoe":
                        drive(pickaxe, ex, state)
                        self.assertEqual(state.count("wooden_pickaxe"), 1)
                self.assertEqual(ex.acts, ["craft"] * (2 if failed_item == "wooden_hoe" else 1))

    def test_backoff_blocks_building_a_table_but_not_using_a_known_or_held_table(self):
        world = CraftWorld(
            items={"oak_log": 1, "oak_planks": 8, "stick": 2, "wheat_seeds": 1},
            tables=[(2, 64, 0)],
            crafts=[(ApiError("window_timeout", self._SLOT_TIMEOUT), {})],
        )
        ex, state = world.session()
        pickaxe = CraftGear(item="wooden_pickaxe")
        self.assertTrue(pickaxe.can_start(state))
        self.assertTrue(PlantSeed().can_start(state))
        with patch("mcagent.skills.recipes.time.monotonic", return_value=100.0), patch("time.sleep"):
            with self.assertRaisesRegex(Replan, "updateSlot:0"):
                drive(craft_recipe(ex, state, "oak_planks", goal_qty=12), ex)
            for skill in (CraftGear, PlantSeed):
                self.assertIn("合成 crafting_table 暂缓：2×2 槽位确认故障退避", skill.blocked(state))
            self.assertFalse(pickaxe.can_start(state))

            KNOWN_TABLES.append((2, 64, 0))
            self.assertTrue(pickaxe.can_start(state))
            self.assertTrue(PlantSeed().can_start(state))

            KNOWN_TABLES.clear()
            world.items["crafting_table"] = 1
            state.set_inventory(world.inventory())
            self.assertTrue(pickaxe.can_start(state))
            self.assertTrue(PlantSeed().can_start(state))

    def test_backoff_blocks_log_conversion_even_with_sticks_and_a_table(self):
        world = CraftWorld(
            items={"oak_log": 1, "birch_log": 1, "stick": 2, "crafting_table": 1, "wheat_seeds": 1},
            crafts=[(ApiError("window_timeout", self._SLOT_TIMEOUT), {})],
        )
        ex, state = world.session()
        pickaxe = CraftGear(item="wooden_pickaxe")
        with patch("mcagent.skills.recipes.time.monotonic", return_value=100.0), patch("time.sleep"):
            with self.assertRaisesRegex(Replan, "updateSlot:0"):
                drive(craft_recipe(ex, state, "oak_planks"), ex)
            self.assertFalse(pickaxe.can_start(state))
            for skill in (CraftGear, PlantSeed):
                self.assertIn("合成 oak_planks 暂缓：2×2 槽位确认故障退避", skill.blocked(state))

            world.items["birch_planks"] = 2
            state.set_inventory(world.inventory())
            self.assertFalse(pickaxe.can_start(state))  # 木镐仍缺一块板；木锄已够。
            self.assertTrue(PlantSeed().can_start(state))

    def test_known_table_timeout_cools_only_that_station_and_craft_gear_places_replacement(self):
        old = (2, 64, 0)
        new = (1, 64, 0)
        for starter in (True, False):
            for carried in (True, False):
                with self.subTest(starter=starter, carried=carried):
                    item = "stone_pickaxe"
                    supply = {"crafting_table": 1} if carried else {"oak_planks": 4}
                    make_table = [] if carried else [
                        ({"gained": 1}, {"oak_planks": -4, "crafting_table": 1}),
                    ]
                    world = CraftWorld(
                        items={"stick": 2, "cobblestone": 3, **supply},
                        tables=[old],
                        crafts=[
                            (ApiError("window_timeout", "windowOpen"), {}),
                            *make_table,
                            ({"gained": 1}, {item: 1, "cobblestone": -3, "stick": -2}),
                        ],
                    )
                    world.blocks.update({(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"})
                    ex, state = world.session()
                    memo = memo_for(state)
                    memo.mark_reachable(old, category="station", block="crafting_table")
                    KNOWN_TABLES[:] = [old]
                    with patch("time.sleep"):
                        with self.assertRaisesRegex(Replan, "window_timeout.*未观测到扣料或产出"):
                            flow = CraftGear(item=item) if starter else craft_recipe(ex, state, item)
                            drive(flow, ex, state)
                    self.assertEqual(ex.acts, ["craft"])
                    self.assertTrue(memo.is_blocked(old, category="station"))
                    self.assertNotIn(old, KNOWN_TABLES)
                    self.assertFalse(memo.is_blocked(old, dimension="the_nether", category="station"))
                    with self.assertRaises(EnvBlocked):
                        drive(craft_recipe(ex, state, item, table_pos=old), ex)
                    self.assertEqual(ex.acts, ["craft"])

                    flow = CraftGear(item=item) if starter else craft_recipe(ex, state, item)
                    steps = drive(flow, ex, state)
                    expected = [] if carried else ["craft"]
                    self.assertEqual([step["op"] for step in steps], expected + ["place", "craft", "dig"])
                    self.assertEqual(steps[-3]["pos"], list(new))
                    self.assertEqual(steps[-1]["pos"], list(new))
                    self.assertNotIn(new, world.blocks)
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertEqual(world.blocks[old], "crafting_table")
                    self.assertTrue(memo.is_blocked(old, category="station"))
                    self.assertEqual(state.count(item), 1)

    def test_known_table_with_inventory_changes_is_not_cooled(self):
        table = (2, 64, 0)
        for gained in (0, 1):
            with self.subTest(gained=gained):
                world = CraftWorld(
                    items={"cobblestone": 6, "stick": 4},
                    tables=[table],
                    crafts=[(ApiError("window_timeout", self._SLOT_TIMEOUT),
                             {"stone_pickaxe": gained, "cobblestone": -3, "stick": -2})],
                )
                ex, state = world.session()
                with patch("time.sleep"):
                    if gained:
                        drive(craft_recipe(ex, state, "stone_pickaxe"), ex)
                        self.assertEqual(state.count("stone_pickaxe"), 1)
                    else:
                        with self.assertRaisesRegex(Replan, "材料减少"):
                            drive(craft_recipe(ex, state, "stone_pickaxe"), ex)
                        with self.assertRaisesRegex(Replan, "退避"):
                            drive(craft_recipe(ex, state, "stone_pickaxe"), ex)
                self.assertEqual(ex.acts, ["craft"])
                self.assertFalse(memo_for(state).is_blocked(table, category="station"))

    def test_smelt_iron_spare_pick_places_a_table_after_station_timeout(self):
        old = (2, 64, 0)
        world = CraftWorld(
            items={"stone_pickaxe": 1, "cobblestone": 3, "stick": 2, "crafting_table": 1},
            tables=[old],
            crafts=[
                (ApiError("window_timeout", "windowOpen"), {}),
                ({"gained": 1}, {"stone_pickaxe": 1, "cobblestone": -3, "stick": -2}),
            ],
        )
        world.blocks.update({(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"})
        ex, state = world.session()
        with patch("time.sleep"), self.assertRaisesRegex(Replan, "window_timeout"):
            drive(try_craft_spare_stone_pick(ex, state, surface_spare=True), ex)
        self.assertEqual(ex.acts, ["craft"])
        self.assertTrue(memo_for(state).is_blocked(old, category="station"))

        steps = drive(try_craft_spare_stone_pick(ex, state, surface_spare=True), ex)
        self.assertEqual([step["op"] for step in steps], ["place", "craft", "dig"])
        self.assertEqual(steps[0]["pos"], [1, 64, 0])
        self.assertEqual(steps[-1]["pos"], steps[0]["pos"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_pickaxe"), 2)

    def test_late_output_recovers_but_spent_material_without_output_never_resends(self):
        for starter in (False, True):
            for output_arrives in (False, True):
                with self.subTest(starter=starter, output_arrives=output_arrives):
                    world = CraftWorld(
                        items={"oak_log": 2},
                        crafts=[(ApiError("bad_args", self._SLOT_TIMEOUT), {"oak_log": -1})],
                    )
                    ex, state = world.session()
                    if starter:
                        flow = _craft_with_space(ex, state, "oak_planks")
                        other_flow = craft_recipe(ex, state, "oak_planks")
                    else:
                        flow = craft_recipe(ex, state, "oak_planks")
                        other_flow = _craft_with_space(ex, state, "oak_planks")

                    def sync_slots(_):
                        if output_arrives:
                            world.items["oak_planks"] = 4

                    with patch("time.sleep", side_effect=sync_slots):
                        if output_arrives:
                            steps = drive(flow, ex)
                            self.assertEqual([step["op"] for step in steps], ["craft"])
                            self.assertEqual(state.count("oak_planks"), 4)
                        else:
                            with self.assertRaisesRegex(Replan, "材料减少"):
                                drive(flow, ex)
                            with self.assertRaisesRegex(Replan, "退避"):
                                drive(other_flow, ex)
                    self.assertEqual(state.count("oak_log"), 1)
                    self.assertEqual(ex.acts, ["craft"])


if __name__ == "__main__":
    unittest.main()
