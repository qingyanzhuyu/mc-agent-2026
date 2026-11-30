"""Offline regressions for lost tools and misleading surface heights on mine return."""
import unittest

from mcagent.runtime import EnvBlocked
from mcagent.skills import mine_return
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_loop_soak import RichGridWorld


class _ReturnWorld(RichGridWorld):
    def __init__(self, blocks, items, *, pos=(0.5, 59, 0.5), held=None, break_pick=False):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.held = held
        self.break_pick = break_pick
        self.dug_with = []

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv["held"] = {"name": self.held} if self.held else None
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return result

    def dig(self, pos, collect=True, *, stop_on=None):
        self.dug_with.append((self.blocks.get(tuple(pos)), self.held))
        result = super().dig(pos, collect, stop_on=stop_on)
        if self.break_pick:
            del self.items[self.held]
            self.held = None
            self.break_pick = False
        return result


def _step_blocks(material):
    return {
        (0, 58, 0): "stone", (1, 59, 0): "stone",
        (0, 61, 0): material, (1, 60, 0): material, (1, 61, 0): material,
        (-1, 58, 0): "stone",  # table support clear of the stairs
        # Cover the starting tunnel without roofing either stair exit.
        **{(x, 61, z): "stone" for x, z in ((2, 0), (-2, 0), (0, 2), (0, -2))},
    }


def _run(flow, ex, state):
    result = None

    def capture():
        nonlocal result
        result = yield from flow

    drive(capture(), ex, state)
    return result


class MineReturnNoHandRockTests(unittest.TestCase):
    def test_crafts_and_equips_a_pick_before_excavating_stone(self):
        for pick, items in (
            ("stone_pickaxe", {"oak_log": 2, "cobblestone": 3}),
            ("wooden_pickaxe", {"oak_log": 3}),
        ):
            with self.subTest(pick=pick):
                world = _ReturnWorld(_step_blocks("stone"), items)
                ex, state = world.session()
                self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
                self.assertEqual(world.dug_with, [("stone", pick)] * 3)
                self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_reuses_a_reachable_table_when_only_sticks_and_cobblestone_remain(self):
        blocks = {**_step_blocks("stone"), (-1, 59, 0): "crafting_table"}
        world = _ReturnWorld(blocks, {"stick": 2, "cobblestone": 3}, held="cobblestone")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")] * 3)
        self.assertNotIn("place", ex.acts)

    def test_no_pick_or_wood_blocks_hard_steps_without_a_dig(self):
        for material in ("stone", "cobblestone", "deepslate", "andesite", "diorite", "granite", "copper_ore", "oak_leaves"):
            with self.subTest(material=material):
                blocks = {**_step_blocks(material), (0, 62, 0): "stone"}
                world = _ReturnWorld(blocks, {"cobblestone": 3}, held="cobblestone")
                ex, state = world.session()
                with self.assertRaisesRegex(EnvBlocked, "失镐.*无.*木料.*不可.*凿石"):
                    drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
                self.assertNotIn("dig", ex.acts)

    def test_replaces_the_last_pick_when_it_breaks_mid_step(self):
        items = {"wooden_pickaxe": 1, "oak_log": 2, "cobblestone": 3}
        world = _ReturnWorld(_step_blocks("stone"), items, held="wooden_pickaxe", break_pick=True)
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("stone", "wooden_pickaxe"), ("stone", "stone_pickaxe"),
                                          ("stone", "stone_pickaxe")])

    def test_switches_to_dirt_if_the_last_pick_breaks_and_cannot_be_replaced(self):
        blocks = {**_step_blocks("stone"), (-1, 59, 0): "stone", (-1, 60, 0): "dirt", (-1, 61, 0): "dirt"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1}, held="wooden_pickaxe", break_pick=True)
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=2), ex, state))
        self.assertEqual(world.dug_with, [("stone", "wooden_pickaxe"), ("dirt", None), ("dirt", None)])
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_prefers_the_ore_free_rock_step(self):
        ores = {(1, 60, 0): "iron_ore", (1, 61, 0): "deepslate_iron_ore"}
        blocks = {**_step_blocks("stone"), **ores,
                  (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone"}
        for pick in ("wooden_pickaxe", "stone_pickaxe"):
            with self.subTest(pick=pick):
                world = _ReturnWorld(blocks, {pick: 1}, held=pick)
                ex, state = world.session()
                self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
                self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
                self.assertEqual(world.dug_with, [("stone", pick)] * 3)
                self.assertEqual({pos: world.blocks[pos] for pos in ores}, ores)
                if pick == "wooden_pickaxe":
                    self.assertEqual(
                        {e.pos: e.block for e in memo_for(state).query("iron_ore")}, ores,
                    )

    def test_equips_a_harvesting_pick_when_the_ore_step_is_the_only_way_out(self):
        blocks = {**_step_blocks("stone"), (1, 60, 0): "iron_ore"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1, "wooden_pickaxe": 1}, held="wooden_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertIn(("iron_ore", "stone_pickaxe"), world.dug_with)
        self.assertNotIn((1, 60, 0), world.blocks)

    def test_keeps_ore_when_the_stone_pick_breaks_after_the_first_cut(self):
        ore_pos = (1, 60, 0)
        blocks = {**_step_blocks("stone"), ore_pos: "iron_ore"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1, "wooden_pickaxe": 1},
                             held="stone_pickaxe", break_pick=True)
        ex, state = world.session()
        self.assertFalse(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")])
        self.assertEqual(world.blocks[ore_pos], "iron_ore")
        self.assertEqual([e.pos for e in memo_for(state).query("iron_ore")], [ore_pos])

    def test_rechecks_the_cut_after_equip_and_switches_to_the_side_step(self):
        ore_pos = (1, 60, 0)
        blocks = {**_step_blocks("stone"), (0, 61, 0): "dirt",
                  (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone"}

        class ReplacedBlockWorld(_ReturnWorld):
            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.blocks[ore_pos] = "iron_ore"
                return result

        world = ReplacedBlockWorld(blocks, {"wooden_pickaxe": 1})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
        self.assertEqual(world.dug_with, [("dirt", None), ("stone", "wooden_pickaxe"), ("stone", "wooden_pickaxe")])
        self.assertEqual(world.blocks[ore_pos], "iron_ore")
        self.assertEqual([e.pos for e in memo_for(state).query("iron_ore")], [ore_pos])

    def test_no_supported_table_site_stops_instead_of_reentering_return(self):
        blocks = _step_blocks("stone")
        del blocks[-1, 58, 0]
        world = _ReturnWorld(blocks, {"oak_log": 2, "cobblestone": 3})
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "失镐.*无可用工作台.*不可.*凿石"):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("dig", ex.acts)

    def test_takes_the_dirt_step_instead_of_digging_the_first_rock_step(self):
        blocks = {**_step_blocks("dirt"), (1, 61, 0): "deepslate",
                  (-1, 59, 0): "stone", (-1, 60, 0): "dirt", (-1, 61, 0): "dirt"}
        world = _ReturnWorld(blocks, {})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("dirt", None)] * 3)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_follows_the_existing_shaft_route_without_tools(self):
        world = _ReturnWorld({(0, 61, 0): "stone", (3, 63, 0): "dirt"}, {})
        ex, state = world.session()
        memo_for(state).set_mine_shaft([3, 64, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [3.5, 64.0, 0.5])
        self.assertNotIn("dig", ex.acts)

    def test_surface_reference_prefers_entry_then_the_local_median(self):
        _, state = _ReturnWorld({}, {}).session()
        memo = memo_for(state)
        memo.set_spawn([0, 62, 0])
        memo.set_camp([1, 63, 0], crafting_table=[2, 63, 0])
        mine_return.record_mine_trail(state, [(5, 105, 0), (0, 59, 0)], scope=state.world_scope())
        trail = mine_return._return_trail(state, state.pos)
        self.assertEqual(mine_return._reference_surface_y(state, "overworld", trail), 63)
        memo.set_spawn([150, 85, 0], overwrite=True)
        self.assertEqual(mine_return._reference_surface_y(state, "overworld", trail), 63)
        memo.set_mine_shaft([0, 58, 0])
        self.assertEqual(mine_return._reference_surface_y(state, "overworld", trail), 58)

    def test_open_sky_at_y60_stops_climbing_even_with_high_reference(self):
        world = _ReturnWorld(_step_blocks("dirt"), {})
        ex, state = world.session()
        memo_for(state).set_spawn([0, 90, 0])
        # No path to the historical anchor, but there is a one-step exit from the local tunnel.
        climb = mine_return._climb_out_stairs(
            ex, state, reference_y=mine_return._reference_surface_y(state, "overworld"), max_steps=1,
        )
        self.assertTrue(_run(climb, ex, state))
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_artificial_roof_only_counts_as_surface_at_or_above_the_reference(self):
        world = _ReturnWorld({(0, 64, 0): "oak_planks"}, {}, pos=(0.5, 60, 0.5))
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft([0, 90, 0])
        self.assertFalse(_run(mine_return._climb_out_stairs(ex, state, reference_y=90, max_steps=1), ex, state))
        memo.set_mine_shaft([0, 60, 0])
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertFalse(ex.acts)
