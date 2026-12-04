"""P6 磁石契约。指南针组件与箱面均由各用例提供。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.lodestone import AttuneLodestone, _StoneFuel, _fire_stone, lodestone_inputs_ready
from mcagent.skills.recipes import RECIPES, _ingredient_items, craft_recipe
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import harvest_passive_landmarks, memo_for


_STONE = (2, 64, 0)
_CHEST = (0, 64, 2)
_PLACEMENT = (1, 64, 0)
_ADV = "minecraft:adventure/use_lodestone"


def _find(*matches):
    return {"blocks": [{"name": name, "pos": list(pos)} for name, pos in matches]}


def _progress(done=False):
    return {"ready": True, "advancements": [{"id": _ADV, "status": "completed"}] if done else []}


class LodestoneWorld(ScriptedWorld):
    def __init__(self, *, items=None, placed=True, expose_tracker=True):
        ground = {(x, 63, z): "stone" for x in range(-2, 5) for z in range(-2, 5)}
        if placed:
            ground[_STONE] = "lodestone"
        super().__init__(blocks=ground, items={"compass": 1} if items is None else items)
        self.st["dimension"] = "overworld"
        self.binding = None
        self.expose_tracker = expose_tracker
        self.selected = None

    def make_narrow_stair(self):
        self.blocks.update({(x, y, z): "stone" for x in range(-2, 3) for y in range(63, 68) for z in range(-2, 3)})
        for cell in ((0, 64, 0), (0, 65, 0), (1, 64, 0), (1, 65, 0), (-1, 65, 0), (-1, 66, 0)):
            del self.blocks[cell]
        self.blocks[0, 64, -1] = "bedrock"
        self.st["is_day"] = False

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv["items"]:
            if row["name"] == "compass" and self.expose_tracker and self.binding is not None:
                row["components"] = {"minecraft:lodestone_tracker": {
                    "tracked": True, "target": {"pos": list(self.binding), "dimension": "minecraft:overworld"}}}
            if row["name"] == self.selected:
                inv["held"] = row
        return inv


def _equip(world, *, item, slot, **kwargs):
    world.selected = item
    return {"held": {"name": item}}


def _bind(world, *, pos, item, **kwargs):
    world.binding = tuple(pos)
    return {"block": "lodestone", "changed": True}


def _craft(world, *, item, count, **kwargs):
    recipe = RECIPES[item]
    for ingredient, need in recipe.ingredients:
        if ingredient.startswith("#"):
            ingredient = next(name for name in _ingredient_items(ingredient)
                              if world.items.get(name, 0) >= need * count)
        world.items[ingredient] -= need * count
    world.items[item] = world.items.get(item, 0) + recipe.output * count
    return {"crafted": item, "gained": recipe.output * count}


class LodestoneFurnaceWorld(LodestoneWorld):
    def find_blocks(self, types, **kwargs):
        return _find(*((name, pos) for pos, name in self.blocks.items() if name in types))

    def craft(self, item, count=1, *, stop_on=None):
        if RECIPES[item].requires_table:
            assert "crafting_table" in self.blocks.values()
        return _craft(self, item=item, count=count)


class LodestoneTests(unittest.TestCase):
    def test_ready_supply_counts_cutter_recipe_and_smelting_capacity(self):
        base = {"iron_ingot": 6, "redstone": 1, "crafting_table": 1}
        for items, ready in (
            ({"stone": 11}, True),
            ({"stone": 10}, False),
            ({"stone": 8, "stonecutter": 1, "iron_ingot": 5}, True),
            ({"cobblestone": 11, "furnace": 1, "coal": 2}, True),
            ({"cobblestone": 11, "furnace": 1, "coal": 1}, False),
            ({"cobblestone": 11, "coal": 2}, False),
            ({"cobblestone": 19, "coal": 2}, True),
        ):
            with self.subTest(items=items):
                _, state = LodestoneWorld(items=base | items, placed=False).session()
                self.assertEqual(lodestone_inputs_ready(state, state.st, memo_for(state)), ready)

    def test_nearby_lodestone_needs_a_current_compass_or_its_recipe(self):
        _, state = LodestoneWorld().session()
        memo = memo_for(state)
        memo.record_station("lodestone", _STONE, dimension="the_nether")
        self.assertFalse(lodestone_inputs_ready(state, state.st, memo))
        harvest_passive_landmarks(state, blocks=_find(("lodestone", _STONE))["blocks"])
        self.assertTrue(lodestone_inputs_ready(state, state.st, memo))
        state.invalidate_inventory()
        self.assertFalse(lodestone_inputs_ready(state, state.st, memo))

    def test_only_a_normal_furnace_unlocks_a_funded_burn(self):
        _, state = LodestoneWorld(items={
            "crafting_table": 1, "iron_ingot": 6, "redstone": 1, "cobblestone": 11, "coal": 2,
        }, placed=False).session()
        memo = memo_for(state)
        memo.record_station("blast_furnace", _STONE)
        memo.record_station("smoker", _CHEST)
        self.assertFalse(lodestone_inputs_ready(state, state.st, memo))
        memo.record_station("furnace", _PLACEMENT)
        self.assertTrue(lodestone_inputs_ready(state, state.st, memo))

    def test_narrow_mine_stair_carves_and_binds_without_plugging_the_exit(self):
        world = LodestoneWorld(items={
            "iron_ingot": 5, "redstone": 1, "chiseled_stone_bricks": 8, "stone_pickaxe": 1,
        }, placed=False)
        world.make_narrow_stair()
        # A reachable bench at the end of the flat tread, not in the recess.
        table_pos = _STONE
        world.blocks[table_pos] = "crafting_table"
        table = _find(("crafting_table", table_pos))
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(), table)
        world.queue("craft", _craft, _craft)
        world.queue("equip", _equip)
        world.queue("interact", _bind)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table_pos)

        steps = drive(AttuneLodestone(), ex, state)

        self.assertEqual([tuple(args["pos"]) for method, args in world.calls if method == "dig"],
                         [(0, 65, 1), (0, 64, 1)])
        self.assertTrue(steps[-1]["variant_confirmed"])
        self.assertEqual(world.binding, (0, 64, 1))
        self.assertNotIn(_PLACEMENT, world.blocks)
        self.assertNotIn((-1, 65, 0), world.blocks)
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        world.assert_exhausted()

    def test_protected_stair_niche_hangs_before_preparing_stone(self):
        world = LodestoneWorld(items={
            "compass": 1, "iron_ingot": 1, "cobblestone": 20, "coal": 2, "stone_pickaxe": 1,
        }, placed=False)
        world.make_narrow_stair()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(), _find())
        world.queue("dig", ApiError("protected_region", "server restored the wall"))
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(AttuneLodestone(), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "placement_sites:2")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[0, 65, 1], "stone")
        world.assert_exhausted()

    def test_new_local_crafting_table_uses_niche_not_retreat(self):
        world = LodestoneFurnaceWorld(items={
            "compass": 1, "iron_ingot": 1, "cobblestone": 20, "coal": 2, "stone_pickaxe": 1, "crafting_table": 1,
        }, placed=False)
        world.make_narrow_stair()
        world.queue("advancements", _progress())
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(AttuneLodestone(), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "placement_sites:2")
        self.assertEqual(world.blocks[0, 64, 1], "crafting_table")
        self.assertNotIn(_PLACEMENT, world.blocks)
        self.assertEqual(ex.acts, ["dig", "dig", "place"])

    @patch("mcagent.skills.lodestone.time.sleep")
    def test_smelt_lodestone_stone_with_local_furnace_and_fuel(self, _sleep):
        for items, fuel, reuse in (
            ({"crafting_table": 1, "coal": 2}, ("coal", 2), False),
            ({"crafting_table": 1, "oak_log": 2}, ("oak_planks", 8), False),
            ({"oak_log": 3}, ("oak_planks", 8), False),
            ({"stone": 8, "oak_log": 2}, ("oak_planks", 3), False),
            ({"coal": 2}, ("coal", 2), True),
        ):
            with self.subTest(items=items, reuse=reuse):
                stone = items.get("stone", 0)
                cobble_to_fire = 12 - stone
                cobble_stock = cobble_to_fire + (0 if reuse else 8)
                verify_advancement = items == {"crafting_table": 1, "coal": 2}
                world = LodestoneFurnaceWorld(items={
                    "iron_ingot": 5, "redstone": 1, "stone_pickaxe": 1,
                    "cobblestone": cobble_stock, **items,
                }, placed=False, expose_tracker=not verify_advancement)
                if reuse:
                    world.blocks[_STONE] = "furnace"
                    world.blocks[_CHEST] = "crafting_table"

                def furnace_view(world, *, target, **_):
                    self.assertEqual(world.blocks.get(tuple(target["pos"])), "furnace")
                    return {"window": "furnace", "sections": {
                        "input": [], "fuel": [],
                        "output": [{"name": "stone", "count": cobble_to_fire}] if smelted else [],
                    }}

                def put(world, *, target, ops, **_):
                    nonlocal smelted
                    furnace_view(world, target=target)
                    op, = ops
                    item, count = op["item"], op["count"]
                    expected = (*fuel, "fuel") if loaded else ("cobblestone", cobble_to_fire, "input")
                    self.assertEqual((item, count, op["to"]), expected)
                    self.assertGreaterEqual(world.items[item], count)
                    world.items[item] -= count
                    smelted = bool(loaded)
                    loaded.append(item)
                    return {"done": [op]}

                def take(world, *, target, ops, **_):
                    nonlocal smelted
                    self.assertEqual(furnace_view(world, target=target)["sections"]["output"],
                                     [{"name": "stone", "count": cobble_to_fire}])
                    self.assertEqual(ops, [{"op": "take", "from": "output", "item": "stone",
                                           "count": cobble_to_fire}])
                    world.items["stone"] = world.items.get("stone", 0) + cobble_to_fire
                    smelted = False
                    return {"done": [{"op": "take", "from": "output", "took": {"stone": cobble_to_fire}}]}

                loaded, smelted = [], False
                world.queue("advancements", _progress())
                if verify_advancement:
                    world.queue("advancements", lambda w, **_: _progress(w.blocks.get(w.binding) == "lodestone"))
                world.queue("window_view", furnace_view, furnace_view, furnace_view)
                world.queue("window_act", put, put, take)
                world.queue("equip", *([_equip] if reuse else [_equip, _equip]))
                world.queue("interact", _bind)
                ex, state = world.session()
                if reuse:
                    memo_for(state).record_station("crafting_table", _CHEST)
                    memo_for(state).record_station("furnace", _STONE)

                self.assertTrue(AttuneLodestone.materials_ready(state))
                plan = AttuneLodestone.material_plan({}, state)
                self.assertTrue(AttuneLodestone().can_start(state))
                self.assertIn(("cobblestone", cobble_stock, "consume"), plan)
                if "oak_log" in items:
                    self.assertEqual(sum(n for item, n, _ in plan if item == "oak_log"), items["oak_log"])
                with patch("mcagent.skills.lodestone.craft_recipe", wraps=craft_recipe) as craft_at:
                    steps = drive(AttuneLodestone(), ex, state)

                table_pos, = (pos for pos, name in world.blocks.items() if name == "crafting_table")
                products = ("compass", "stone_bricks", "stone_brick_slab", "chiseled_stone_bricks", "lodestone")
                self.assertEqual(
                    [(call.args[2], tuple(call.kwargs.get("table_pos") or ()))
                     for call in craft_at.call_args_list if call.args[2] in products],
                    [(item, table_pos) for item in products],
                )
                self.assertNotIn("move_to", ex.acts)

                self.assertTrue(steps[-1]["advancement_confirmed" if verify_advancement else "variant_confirmed"])
                self.assertEqual(world.blocks[world.binding], "lodestone")
                self.assertEqual(state.count("furnace"), 0 if reuse else 1)
                self.assertEqual([pos for pos, name in world.blocks.items() if name == "furnace"],
                                 [_STONE] if reuse else [])
                world.assert_exhausted()

    def test_insufficient_cobblestone_does_not_fund_lodestone(self):
        planner = RulePlanner()
        for stone in (0, 7, 12):
            with self.subTest(stone=stone):
                _, state = LodestoneWorld(items={
                    "iron_ingot": 8, "redstone": 1, "crafting_table": 1, "cobblestone": 1, "stone": stone,
                }, placed=False).session()

                plan = AttuneLodestone.material_plan({}, state)
                self.assertEqual(sum(n for item, n, mode in plan if (item, mode) == ("stone", "consume")), 12)
                self.assertEqual(planner._materials_ready(AttuneLodestone(), state), stone == 12)

    def test_table_stock_gates_dispatch_and_is_reserved_separately_from_fuel(self):
        for wood, ready, table_material in (
            ({}, False, ("crafting_table", 1, "borrow")),
            ({"oak_planks": 3}, False, ("crafting_table", 1, "borrow")),
            ({"oak_planks": 4}, True, ("oak_planks", 4, "consume")),
            ({"oak_log": 1}, True, ("oak_log", 1, "consume")),
            ({"crafting_table": 1}, True, ("crafting_table", 1, "borrow")),
        ):
            with self.subTest(wood=wood):
                _, state = LodestoneWorld(items={
                    "iron_ingot": 5, "redstone": 1, "cobblestone": 20, "coal": 2, **wood,
                }, placed=False).session()
                self.assertEqual(AttuneLodestone.materials_ready(state), ready)
                self.assertEqual(AttuneLodestone().can_start(state), ready)
                self.assertIn(table_material, AttuneLodestone.material_plan({}, state))

    def test_logs_for_the_table_cannot_also_cover_the_fuel(self):
        world = LodestoneFurnaceWorld(items={
            "iron_ingot": 5, "redstone": 1, "cobblestone": 20, "oak_log": 2,
        }, placed=False)
        world.queue("advancements", _progress())
        ex, state = world.session()

        self.assertFalse(AttuneLodestone.materials_ready(state))
        self.assertFalse(AttuneLodestone().can_start(state))
        with self.assertRaises(EnvBlocked) as caught:
            drive(AttuneLodestone(), ex, state)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertEqual(ex.acts, [])

    def test_crafts_and_places_table_from_local_logs_before_binding(self):
        world = LodestoneFurnaceWorld(items={
            "iron_ingot": 5, "redstone": 1, "chiseled_stone_bricks": 8,
            "oak_log": 3, "birch_log": 1,
        }, placed=False)
        world.queue("advancements", _progress())
        world.queue("equip", _equip)
        world.queue("interact", _bind)
        ex, state = world.session()

        self.assertTrue(AttuneLodestone.materials_ready(state))
        self.assertEqual(sum(n for item, n, _ in AttuneLodestone.material_plan({}, state)
                             if item in {"oak_log", "birch_log"}), 1)
        steps = drive(AttuneLodestone(), ex, state)

        self.assertTrue(steps[-1]["variant_confirmed"])
        self.assertIn("crafting_table", world.blocks.values())
        self.assertEqual(world.items["oak_log"] + world.items["birch_log"], 3)
        self.assertEqual(world.blocks[world.binding], "lodestone")
        world.assert_exhausted()

    def test_smelt_stone_without_placement_site_waits_for_chunk_move(self):
        world = LodestoneFurnaceWorld(items={
            "compass": 1, "iron_ingot": 1, "cobblestone": 20, "coal": 2, "crafting_table": 1,
        }, placed=False)
        world.blocks = {(0, 63, 0): "stone"}
        world.queue("advancements", _progress())
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(AttuneLodestone(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "placement_sites:2")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])

    def test_placement_site_lost_after_crafting_waits_for_chunk_move(self):
        world = LodestoneWorld(items={"lodestone": 1, "iron_ingot": 4, "redstone": 1}, placed=False)
        world.blocks[_CHEST] = "crafting_table"
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(("crafting_table", _CHEST)))

        def craft_then_block_site(w, **kwargs):
            for cell in ((1, 64, 0), (-1, 64, 0), (0, 64, 1), (0, 64, -1)):
                w.blocks[cell] = "bedrock"
            w.invalidate_block_cache(full=True)
            return _craft(w, **kwargs)

        world.queue("craft", craft_then_block_site)
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(AttuneLodestone(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "placement_sites:2")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("compass"), 1)
        self.assertEqual(state.count("lodestone"), 1)
        world.assert_exhausted()

    def test_existing_world_stone_checks_held_and_confirms_binding_without_progress(self):
        world = LodestoneWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("lodestone", _STONE)))
        world.queue("equip", _equip)
        world.queue("interact", _bind)
        ex, state = world.session()
        memo_for(state).record_station("lodestone", _STONE)
        self.assertTrue(AttuneLodestone.materials_ready(state))
        got = drive(AttuneLodestone(), ex, state)
        self.assertEqual(ex.acts, ["equip", "interact"])
        self.assertEqual(world.binding, _STONE)
        self.assertTrue(got[-1]["variant_confirmed"])
        world.assert_exhausted()

    def test_gateway_without_tracker_confirms_binding_by_advancement(self):
        world = LodestoneWorld(expose_tracker=False)
        world.queue("advancements", _progress(), lambda world, **_: _progress(world.binding == _STONE))
        world.queue("find_blocks", _find(("lodestone", _STONE)))
        world.queue("equip", _equip)

        def interact(world, *, item, pos, **_):
            self.assertEqual(item, "compass")
            world.binding = tuple(pos)
            return {"block": "lodestone", "changed": False}

        world.queue("interact", interact)
        ex, state = world.session()
        steps = drive(AttuneLodestone(), ex, state)
        self.assertEqual(ex.acts, ["equip", "interact"])
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_existing_container_stone_is_taken_as_a_single_verified_item(self):
        world = LodestoneWorld(placed=False)
        world.blocks[_CHEST] = "chest"
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(("chest", _CHEST)))
        world.queue(
            "window_view",
            {"window": "generic_9x3", "target": "chest", "sections": {"container": [{"name": "lodestone", "count": 1}]}},
            {"window": "generic_9x3", "target": "chest", "sections": {"container": []}},
        )

        def take(world, *, ops, **kwargs):
            self.assertEqual(ops, [{"op": "take", "item": "lodestone", "count": 1, "from": "container"}])
            world.items["lodestone"] = 1
            return {"done": [{"op": "take", "took": {"lodestone": 1}, "from": "container"}]}

        world.queue("window_act", take)
        world.queue("equip", _equip)
        world.queue("interact", _bind)
        ex, state = world.session()
        drive(AttuneLodestone(), ex, state)
        self.assertEqual(ex.acts, ["window/view", "window/act", "window/view", "place", "equip", "interact"])
        self.assertEqual(world.blocks[_PLACEMENT], "lodestone")
        world.assert_exhausted()

    def test_prefers_prepared_chiseled_bricks_and_crafts_both_outputs(self):
        world = LodestoneWorld(items={"iron_ingot": 5, "redstone": 1, "chiseled_stone_bricks": 8}, placed=False)
        world.blocks[_CHEST] = "crafting_table"
        table = _find(("crafting_table", _CHEST))
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(), table)
        world.queue("craft", _craft, _craft)
        world.queue("equip", _equip)
        world.queue("interact", _bind)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", _CHEST)
        plan = AttuneLodestone.material_plan({}, state)
        self.assertEqual(set(plan), {("iron_ingot", 5, "consume"), ("redstone", 1, "consume"),
                                    ("chiseled_stone_bricks", 8, "consume")})
        drive(AttuneLodestone(), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft", "place", "equip", "interact"])
        self.assertEqual(world.binding, _PLACEMENT)
        world.assert_exhausted()

    def test_stone_budget_rounds_batches_after_existing_slabs(self):
        world = LodestoneWorld(items={"iron_ingot": 1, "compass": 1, "stone_brick_slab": 4,
                                      "chiseled_stone_bricks": 2, "stone": 8}, placed=False)
        _, state = world.session()
        memo_for(state).record_station("crafting_table", _CHEST)
        self.assertEqual(set(AttuneLodestone.material_plan({}, state)), {
            ("compass", 1, "consume"), ("iron_ingot", 1, "consume"), ("stone", 8, "consume"),
            ("stone_brick_slab", 4, "consume"), ("chiseled_stone_bricks", 2, "consume"),
        })

    def test_stone_budget_prefers_eight_stone_with_existing_cutter(self):
        world = LodestoneWorld(items={"compass": 1, "iron_ingot": 1, "stonecutter": 1,
                                      "cobblestone": 12, "coal": 2, "crafting_table": 1}, placed=False)
        _, state = world.session()
        plan = AttuneLodestone.material_plan({}, state)
        self.assertIn(("cobblestone", 8, "consume"), plan)
        self.assertIn(("coal", 1, "consume"), plan)
        self.assertIn(("stonecutter", 1, "borrow"), plan)

    @patch("mcagent.skills.lodestone.time")
    def test_fire_stone_collects_eight_at_sixty_seconds(self, clock):
        world = LodestoneWorld(items={"cobblestone": 8, "coal": 1}, placed=False)
        world.blocks[_STONE] = "furnace"
        world.blocks[_CHEST] = "crafting_table"
        world.queue("find_blocks", _find(("furnace", _STONE)))
        elapsed = 0
        polls = []

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds

        clock.monotonic.side_effect = lambda: elapsed
        clock.sleep.side_effect = sleep

        def view(world, **_):
            polls.append(elapsed)
            burning = 0 < elapsed < 60
            produced = 8 if elapsed >= 60 and not world.items.get("stone") else 0
            return {
                "window": "furnace",
                "sections": {
                    "input": [{"name": "cobblestone", "count": 8}] if burning else [],
                    "fuel": [],
                    "output": [{"name": "stone", "count": produced}] if produced else [],
                },
                "info": {"burning": burning},
            }

        def put(world, *, ops, **_):
            op, = ops
            world.items[op["item"]] -= op["count"]
            return {"done": ops}

        def take(world, *, ops, **_):
            self.assertEqual(ops, [{"op": "take", "from": "output", "item": "stone", "count": 8}])
            self.assertEqual(elapsed, 60)
            world.items["stone"] = 8
            return {"done": [{"op": "take", "from": "output", "took": {"stone": 8}}]}

        world.queue("window_view", *[view] * 14)  # Empty check, 12 polls, and verification after take.
        world.queue("window_act", put, put, take)
        ex, state = world.session()
        fuel = _StoneFuel("coal", 1, (("coal", 1),))
        drive(_fire_stone(ex, state, 8, fuel, table_pos=_CHEST), ex)
        self.assertEqual(state.count("stone"), 8)
        self.assertEqual(polls, [*range(0, 61, 5), 60])
        world.assert_exhausted()

    def test_missing_compass_and_inputs_replans(self):
        world = LodestoneWorld(items={})
        world.queue("advancements", _progress())
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "普通指南针"):
            drive(AttuneLodestone(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_missing_station_sets_search_area_and_wake_condition(self):
        world = LodestoneWorld(placed=False)
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find())
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(AttuneLodestone(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "station_ready:lodestone")
        self.assertIn("5 个容器候选", caught.exception.searched_volume)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])

    @patch("mcagent.skills.encounter.time.sleep")
    def test_fake_interaction_success_cannot_replace_new_binding_or_progress(self, _sleep):
        for point in (None, (9, 64, 0)):
            with self.subTest(point=point):
                world = LodestoneWorld()
                world.queue("advancements", *[_progress()] * 4)
                world.queue("find_blocks", _find(("lodestone", _STONE)))
                world.queue("equip", _equip)

                def wrong_binding(world, **kwargs):
                    world.binding = point
                    return {"block": "lodestone", "changed": True}

                world.queue("interact", wrong_binding)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "进度.*未确认"):
                    drive(AttuneLodestone(), ex, state)
                self.assertEqual(ex.acts, ["equip", "interact"])
                world.assert_exhausted()

    def test_existing_bound_compass_avoids_repeat_click(self):
        world = LodestoneWorld()
        world.binding = _STONE
        world.queue("advancements", _progress())
        ex, state = world.session()
        step, = drive(AttuneLodestone(), ex, state)
        self.assertTrue(step["variant_confirmed"])
        self.assertFalse(step["advancement_confirmed"])
        self.assertEqual(ex.acts, [])
        self.assertEqual(AttuneLodestone.material_plan({}, state), ())

    def test_abort_after_equip_never_sends_interaction(self):
        world = LodestoneWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("lodestone", _STONE)))
        world.queue("equip", _equip)
        ex, state = world.session()
        skill = AttuneLodestone()
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertEqual(ex.acts, ["equip"])
        world.assert_exhausted()
