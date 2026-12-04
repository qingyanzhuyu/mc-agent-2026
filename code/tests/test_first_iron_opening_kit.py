import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import (
    CraftGear, MineStone, ScoutIsland, has_starter_axe, missing_starter_kit, reset_world_memo,
    starter_kit_stone_shortfall, starter_pick_wood_ready,
)
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron_gear import CraftIronGear
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from tests.test_loop_soak import RichGridWorld


_COSTS = {
    "stone_pickaxe": (3, 2),
    "stone_axe": (3, 2),
    "stone_sword": (2, 1),
    "furnace": (8, 0),
}


class _Quarry(RichGridWorld):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.st["held"] = {"name": "wooden_pickaxe", "durability": [59, 59]}
        self.pending_stone = 0
        self.pick_used = []

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "held": self.st["held"]}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.st["held"] = {"name": item, "durability": [131, 131]}
        return result

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        pick = self.st["held"]["name"]
        self.pick_used.append(pick)
        if result["dug"] == "stone":
            if collect:
                self.items["cobblestone"] += self.pending_stone
                self.pending_stone = 0
            else:
                self.pending_stone += 1
        return {**result, "tool": pick}


class FirstIronOpeningKitTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def craft(self, world, *, item, count, **_):
        stone, sticks = _COSTS[item]
        self.assertEqual(count, 1)
        self.assertGreaterEqual(world.items["cobblestone"], stone)
        self.assertGreaterEqual(world.items["stick"], sticks)
        world.items["cobblestone"] -= stone
        world.items["stick"] -= sticks
        world.items[item] = world.items.get(item, 0) + 1
        return {"crafted": item, "gained": 1, "used_table": True}

    def run_craft(self, ex, state, item, *, opening_kit=True):
        skill = CraftGear(item=item)
        skill.opening_kit = opening_kit
        before = {item: state.count(item)}
        steps = drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state, before), "")
        return steps

    def assert_crafts(self, steps, table, expected):
        self.assertEqual([(step["item"], step["candidate_table"]) for step in steps if step["op"] == "craft"],
                         [(item, table) for item in expected])

    def test_iron_gear_missing_table_supplies_wakes_after_wood_without_moving(self):
        for item, planks, gathered in (
            ("shield", 6, {"oak_log": 1}),
            ("bucket", 0, {"oak_planks": 4}),
        ):
            with self.subTest(item=item):
                # The shield has its recipe planks but none to spare for the table.
                world = ScriptedWorld(items={"iron_ingot": 3, "oak_planks": planks})
                world.queue("find_blocks", {"blocks": []}, {"blocks": []})
                ex, state = world.session()
                skill = CraftIronGear(item=item)
                with self.assertRaises(EnvBlocked) as failed:
                    drive(skill, ex, state)
                self.assertEqual(failed.exception.missing_predicate, "station_ready:crafting_table")
                self.assertEqual(failed.exception.wake_on, "cell_or_inventory_changed")
                self.assertEqual(ex.acts, [])

                planner = RulePlanner()
                key = skill.cooldown_key(state)
                planner.record_environment_block(skill, failed.exception, state)
                world.items["cobblestone"] = 1
                state.set_inventory(world.inventory())
                planner.refresh_environment_blocks(state)
                self.assertIsNotNone(planner.environment_block(key))

                world.items.update(gathered)
                state.set_inventory(world.inventory())
                planner.refresh_environment_blocks(state)
                self.assertIsNone(planner.environment_block(key))

    def test_kit_shortfall_is_incremental_and_pick_wood_accounts_for_the_table(self):
        world = ScriptedWorld(items={"cobblestone": 2, "cobbled_deepslate": 1, "copper_axe": 1, "oak_log": 1})
        _, state = world.session()
        self.assertTrue(has_starter_axe(state))
        self.assertFalse(starter_pick_wood_ready(state))  # One log cannot fund both sticks and a table.
        self.assertEqual(tuple(missing_starter_kit(state)), ("stone_sword", "furnace"))
        self.assertEqual(starter_kit_stone_shortfall(state), 7)
        self.assertEqual(tuple(missing_starter_kit(state, furnace_ready=True)), ("stone_sword",))
        world.items["crafting_table"] = 1
        state.set_inventory(world.inventory())
        self.assertTrue(starter_pick_wood_ready(state))

    def test_existing_table_batches_only_an_affordable_kit(self):
        table = [1, 64, 0]
        for cobble, expected in (
            (3, ("stone_pickaxe",)),
            (6, ("stone_pickaxe", "stone_axe")),
            (15, ("stone_pickaxe", "stone_axe")),  # Reserve the remainder for sword + furnace.
            (16, tuple(_COSTS)),
        ):
            with self.subTest(cobble=cobble):
                world = ScriptedWorld(
                    blocks={(0, 63, 0): "stone", tuple(table): "crafting_table"},
                    items={"cobblestone": cobble, "stick": 5, "wooden_pickaxe": 1, "crafting_table": 1},
                )
                world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": table}]}, {"blocks": []})
                world.queue("craft", *[self.craft] * len(expected))
                ex, state = world.session()
                self.assert_crafts(self.run_craft(ex, state, "stone_pickaxe"), table, expected)
                self.assertEqual(ex.acts, ["craft"] * len(expected))
                self.assertEqual(state.count("cobblestone"), cobble - sum(_COSTS[item][0] for item in expected))
                world.assert_exhausted()

    def test_each_batch_uses_and_reclaims_one_portable_table(self):
        world = ScriptedWorld(
            blocks={(x, 63, z): "stone" for x in range(-2, 3) for z in range(-2, 3)},
            items={"wooden_pickaxe": 1, "cobblestone": 6, "stick": 5, "crafting_table": 1},
        )
        world.queue("find_blocks", *[{"blocks": []}] * 4)
        world.queue("craft", *[self.craft] * 4)
        ex, state = world.session()
        first = self.run_craft(ex, state, "stone_pickaxe")
        table, = (step["pos"] for step in first if step["op"] == "place")
        self.assert_crafts(first, table, ("stone_pickaxe", "stone_axe"))
        self.assertEqual(ex.acts, ["place", "craft", "craft", "dig"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn(tuple(table), world.blocks)
        world.items["cobblestone"] += 10
        state.set_inventory(world.inventory())

        # A second batch uses the same portable table without extra wood.
        second = self.run_craft(ex, state, "stone_sword")
        second_table, = (step["pos"] for step in second if step["op"] == "place")
        self.assert_crafts(second, second_table, ("stone_sword", "furnace"))
        self.assertEqual(ex.acts, ["place", "craft", "craft", "dig"] * 2)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn(tuple(second_table), world.blocks)
        self.assertEqual(state.count("cobblestone"), 0)
        world.assert_exhausted()

    def test_owned_axe_and_portable_blast_furnace_reduce_kit_cost(self):
        table = [1, 64, 0]
        world = ScriptedWorld(
            blocks={(0, 63, 0): "stone", tuple(table): "crafting_table"},
            items={"cobblestone": 5, "stick": 3, "wooden_pickaxe": 1, "copper_axe": 1, "blast_furnace": 1},
        )
        world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": table}]})
        world.queue("craft", self.craft, self.craft)
        ex, state = world.session()
        self.assert_crafts(self.run_craft(ex, state, "stone_pickaxe"), table, ("stone_pickaxe", "stone_sword"))
        self.assertEqual(ex.acts, ["craft", "craft"])
        self.assertEqual(state.count("cobblestone"), 0)
        world.assert_exhausted()

    def test_only_a_confirmed_nearby_iron_furnace_reduces_kit_cost(self):
        table, furnace = [1, 64, 0], [0, 64, 1]
        for block in ("blast_furnace", "air"):
            with self.subTest(block=block):
                expected = ("stone_pickaxe", "stone_axe", "stone_sword")
                if block == "air":
                    expected = expected[:2]
                world = ScriptedWorld(
                    blocks={(0, 63, 0): "stone", tuple(table): "crafting_table", tuple(furnace): block},
                    items={"cobblestone": 8, "stick": 5, "wooden_pickaxe": 1},
                )
                world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": table}]},
                            {"blocks": [{"name": "blast_furnace", "pos": furnace}]})
                world.queue("craft", *[self.craft] * len(expected))
                ex, state = world.session()
                self.assert_crafts(self.run_craft(ex, state, "stone_pickaxe"), table, expected)
                self.assertEqual(ex.acts, ["craft"] * len(expected))
                world.assert_exhausted()

    def test_batch_reprobes_workbench_before_the_next_recipe(self):
        table = [1, 64, 0]
        world = ScriptedWorld(
            blocks={(0, 63, 0): "stone", tuple(table): "crafting_table"},
            items={"cobblestone": 16, "stick": 5, "wooden_pickaxe": 1, "furnace": 1},
        )
        world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": table}]})

        def lose_table(world, **kwargs):
            result = self.craft(world, **kwargs)
            del world.blocks[tuple(table)]
            return result

        world.queue("craft", lose_table)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "工作台原地可交互"):
            self.run_craft(ex, state, "stone_pickaxe")
        self.assertEqual(ex.acts, ["craft"])
        world.assert_exhausted()

    def test_night_quarry_batches_before_resuming_when_cobble_is_already_held(self):
        table = [1, 64, 0]
        stones = [(-1, 64, 0), (0, 64, -1), (0, 64, 1)]
        world = _Quarry(
            blocks={(0, 63, 0): "stone", tuple(table): "crafting_table", **dict.fromkeys(stones, "stone")},
            items={"cobblestone": 16, "stick": 5, "wooden_pickaxe": 1},
        )
        world.st["is_day"] = False
        ex, state = world.session()
        skill = MineStone(count=3, night_start=True)
        skill.opening_kit = True
        self.assert_crafts(drive(skill, ex, state), table, tuple(_COSTS))
        self.assertEqual(ex.acts, ["craft"] * len(_COSTS) + ["equip", "dig", "dig", "dig"])
        self.assertEqual(state.count("cobblestone"), 3)

    def test_surface_quarry_upgrades_at_three_and_counts_only_new_cobble(self):
        table = [1, 64, 0]
        for stock, count, after_upgrade in ((0, 3, 0), (1, 4, 2)):
            with self.subTest(stock=stock, count=count):
                world = _Quarry(
                    blocks={(0, 63, 0): "stone", tuple(table): "crafting_table",
                            **{(-1, y, 0): "stone" for y in range(64, 68)}},
                    items={"cobblestone": stock, "stick": 3, "wooden_pickaxe": 1,
                           "stone_axe": 1, "blast_furnace": 1},
                )
                ex, state = world.session()
                skill = MineStone(count=count)
                skill.opening_kit = True
                steps = drive(skill, ex, state)
                self.assert_crafts(steps, table, ("stone_pickaxe",))
                self.assertEqual(world.pick_used, ["wooden_pickaxe"] * (3 - stock) + ["stone_pickaxe"] * after_upgrade)
                self.assertEqual(state.count("cobblestone"), after_upgrade)
                self.assertEqual(skill.verify_done(state, {"cobblestone": stock}), "")
                if after_upgrade:
                    self.assert_crafts(self.run_craft(ex, state, "stone_sword"), table, ("stone_sword",))
                    self.assertEqual(state.count("cobblestone"), 0)

    def test_default_existing_table_only_crafts_requested_pick(self):
        table = [1, 64, 0]
        world = ScriptedWorld(
            blocks={(0, 63, 0): "stone", tuple(table): "crafting_table"},
            items={"cobblestone": 16, "stick": 5, "wooden_pickaxe": 1},
        )
        world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": table}]})
        world.queue("craft", self.craft)
        ex, state = world.session()
        self.assert_crafts(self.run_craft(ex, state, "stone_pickaxe", opening_kit=False), table, ("stone_pickaxe",))
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("cobblestone"), 13)
        world.assert_exhausted()

    def test_chunk_hint_prefers_crossing_but_keeps_the_headroom_check(self):
        # The normal spiral heads east. The farthest west target has no headroom.
        blocks = {(x, 63, 6): "grass_block" for x in range(-3, 16)}
        blocks[-20, 63, 6] = "grass_block"
        blocks[-20, 65, 6] = "oak_log"
        for hint in (0.0, 24.0):
            with self.subTest(hint=hint):
                reset_world_memo()
                world = RichGridWorld(pos=(6.5, 64, 6.5), blocks=blocks)
                ex, state = world.session()
                scout = ScoutIsland(radius=32)
                scout.chunk_wake_distance = hint
                drive(scout, ex, state)
                self.assertEqual(ex.acts, ["move_to"])
                if hint:
                    self.assertEqual(state.pos[0], -2.5)
                else:
                    self.assertGreater(state.pos[0], 6.5)
