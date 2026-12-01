"""Offline regressions for mine-return tools, cutting stance, and surface detection."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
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
        self.hand_rock = []

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv["held"] = {"name": self.held} if self.held else None
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return result

    def dig(self, pos, collect=True, *, stop_on=None):
        if self.blocks.get(tuple(pos)) == "stone" and self.held not in ("wooden_pickaxe", "stone_pickaxe"):
            self.hand_rock.append(tuple(pos))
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


def _after_first_action(flow, change):
    yield next(flow)
    change()
    return (yield from flow)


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
            ("stone_pickaxe", {"crafting_table": 1, "stick": 2, "cobblestone": 3}),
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

    def test_new_table_retries_one_empty_pick_receipt_before_cutting(self):
        class EmptyCraftOnce(_ReturnWorld):
            def craft(self, item, count=1, *, stop_on=None):
                if not any(action == "craft" for action, _ in self.calls):
                    self.calls.append(("craft", {"item": item}))
                    return {"crafted": item, "gained": 0, "used_table": True}
                return super().craft(item, count, stop_on=stop_on)

        world = EmptyCraftOnce(_step_blocks("stone"), {"crafting_table": 1, "stick": 2, "cobblestone": 3})
        ex, state = world.session()
        with patch("mcagent.skills.recipes.time.sleep"):
            self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")] * 3)
        self.assertEqual(ex.acts.count("craft"), 2)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_no_pick_climbs_one_full_rock_step_then_replans_from_the_higher_cell(self):
        blocks = {
            **_step_blocks("stone"),
            (2, 60, 0): "stone",
            (1, 62, 0): "stone", (2, 61, 0): "stone", (2, 62, 0): "stone",
            # 最新井口判定要求第一阶仍处在有四侧天然顶板的矿道。
            **{(x, 62, z): "stone" for x, z in ((3, 0), (-1, 0), (1, 2), (1, -2))},
        }
        world = _ReturnWorld(blocks, {})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "无镐无法继续破岩出坑") as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertEqual(world.hand_rock, [(0, 61, 0), (1, 60, 0), (1, 61, 0)])
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.hand_rock[3:], [(1, 62, 0), (2, 61, 0), (2, 62, 0)])
        self.assertEqual(state.pos, [2.5, 61.0, 0.5])

    def test_failed_hand_step_does_not_spend_more_rock_on_another_route(self):
        class UnwalkableStairs(_ReturnWorld):
            def move_to(self, *args, **kwargs):
                raise ApiError("path_not_found", "injected blocked landing")

        blocks = {
            **_step_blocks("stone"),
            (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone",
        }
        world = UnwalkableStairs(blocks, {})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "无镐无法继续破岩出坑"):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(world.hand_rock, [(0, 61, 0), (1, 60, 0), (1, 61, 0)])
        self.assertEqual(state.pos, [0.5, 59.0, 0.5])
        self.assertEqual(world.blocks[(-1, 60, 0)], "stone")

    def test_places_supported_step_before_hand_cutting_rock(self):
        blocks = {**_step_blocks("stone"), (0, 61, 0): "air", (0, 62, 0): "stone"}
        world = _ReturnWorld(blocks, {"cobblestone": 3})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])
        self.assertEqual(world.blocks[(-1, 59, 0)], "cobblestone")
        self.assertEqual(world.dug_with, [])

    def test_ore_is_not_a_hand_escape_block(self):
        world = _ReturnWorld(_step_blocks("copper_ore"), {})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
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
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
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

    def test_no_supported_table_site_takes_a_rock_step_instead_of_reentering_return(self):
        blocks = _step_blocks("stone")
        del blocks[-1, 58, 0]
        world = _ReturnWorld(blocks, {"oak_log": 2, "cobblestone": 3})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertNotIn("place", ex.acts)
        self.assertEqual(len(world.hand_rock), 3)

    def test_takes_the_dirt_step_instead_of_digging_the_first_rock_step(self):
        blocks = {**_step_blocks("dirt"), (1, 61, 0): "deepslate",
                  (-1, 59, 0): "stone", (-1, 60, 0): "dirt", (-1, 61, 0): "dirt"}
        world = _ReturnWorld(blocks, {})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertEqual(world.dug_with, [("dirt", None)] * 3)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_wooden_pick_avoids_copper_column_and_climbs_the_stone_step(self):
        blocks = {
            **_step_blocks("stone"),
            (1, 60, 0): "copper_ore", (1, 61, 0): "deepslate_copper_ore",
            (1, 62, 0): "stone",  # going east would still leave a roof overhead
            (-1, 59, 0): "stone", (-1, 60, 0): "stone", (-1, 61, 0): "stone",
        }
        items = {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}
        world = _ReturnWorld(blocks, items, held="wooden_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("stone", "wooden_pickaxe")] * 3)
        self.assertNotIn("craft", ex.acts)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_open_step_beats_excavation_even_with_a_suitable_pick(self):
        blocks = {**_step_blocks("copper_ore"), (-1, 59, 0): "stone"}
        del blocks[0, 61, 0]
        blocks[0, 62, 0] = "stone"  # underground, but takeoff already has clearance
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1}, held="stone_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(state.pos, [-0.5, 60.0, 0.5])

    def test_copper_column_can_be_opened_with_a_stone_pick(self):
        world = _ReturnWorld(_step_blocks("copper_ore"), {"stone_pickaxe": 1})
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("copper_ore", "stone_pickaxe")] * 3)
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_wooden_pick_upgrades_locally_when_only_copper_is_in_the_way(self):
        blocks = {**_step_blocks("copper_ore"), (-1, 59, 0): "crafting_table"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3}, held="wooden_pickaxe")
        ex, state = world.session()
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state, max_climb_steps=1), ex, state))
        self.assertEqual(world.dug_with, [("copper_ore", "stone_pickaxe")] * 3)
        self.assertEqual(state.pos, [1.5, 60.0, 0.5])

    def test_no_upgrade_blocks_copper_without_crafting_another_wooden_pick(self):
        blocks = {**_step_blocks("copper_ore"), (-1, 59, 0): "crafting_table"}
        world = _ReturnWorld(blocks, {"wooden_pickaxe": 1, "stick": 2, "oak_planks": 3}, held="wooden_pickaxe")
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertNotIn("craft", ex.acts)
        self.assertNotIn("dig", ex.acts)

    def test_broken_stone_pick_does_not_downgrade_to_wood_in_a_copper_column(self):
        blocks = {**_step_blocks("copper_ore"), (0, 61, 0): "stone"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1, "wooden_pickaxe": 1}, held="stone_pickaxe", break_pick=True)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(world.dug_with, [("stone", "stone_pickaxe")])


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


class MineReturnStanceTests(unittest.TestCase):
    def test_reselects_from_the_landing_cell_after_the_first_cut(self):
        old_head = (0, 86, 0)
        old_cuts = ((1, 85, 0), (1, 86, 0))
        new_head = (-5, 82, 0)
        new_cut = (-4, 81, 0)
        blocks = {
            (0, 83, 0): "stone", (1, 84, 0): "stone", old_head: "stone",
            **dict.fromkeys(old_cuts, "stone"),
            (-5, 79, 0): "stone", (-4, 80, 0): "stone", new_head: "stone", new_cut: "stone",
        }

        class SlipWorld(_ReturnWorld):
            slip_on_inventory = False

            def slip(self):
                self.st["pos"] = [-4.5, 80.0, 0.5]

            def inventory(self, timeout=10):
                if self.slip_on_inventory:
                    self.slip_on_inventory = False
                    self.slip()
                return super().inventory(timeout)

        for timing in (None, "after_yield", "during_inventory"):
            with self.subTest(timing=timing):
                world = SlipWorld(blocks, {"stone_pickaxe": 1}, pos=(0.5, 84, 0.5),
                                  held="stone_pickaxe")
                ex, state = world.session()
                climb = mine_return._climb_out_stairs(ex, state, reference_y=90, max_steps=2)
                if timing == "after_yield":
                    climb = _after_first_action(climb, world.slip)
                elif timing == "during_inventory":
                    climb = _after_first_action(climb, lambda: setattr(world, "slip_on_inventory", True))
                self.assertTrue(_run(climb, ex, state))
                cuts = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
                if timing is not None:
                    self.assertEqual(cuts, [old_head, new_head, new_cut])
                    self.assertEqual(world.st["pos"], [-3.5, 81.0, 0.5])
                    self.assertTrue(all(world.blocks[pos] == "stone" for pos in old_cuts))
                else:
                    self.assertEqual(cuts, [old_head, *old_cuts])
                    self.assertEqual(world.st["pos"], [1.5, 85.0, 0.5])

    def test_same_cell_with_new_eye_position_switches_to_visible_edge(self):
        east_cut = (1, 60, 0)
        west_cut = (-1, 60, 0)
        blocks = {**_step_blocks("stone"), (0, 64, 0): "stone", (-1, 59, 0): "stone", west_cut: "stone"}
        world = _ReturnWorld(blocks, {"stone_pickaxe": 1}, held="stone_pickaxe")
        ex, state = world.session()
        # Prefer the east trail before its lower cut is occluded by the upper block.
        climb = mine_return._climb_out_stairs(
            ex, state, max_steps=2, trail=[(1.5, 60, 0.5), (0.5, 59, 0.5)],
        )
        self.assertTrue(_run(_after_first_action(
            climb, lambda: world.st.update(pos=[0.99, 59.5, 0.5]),
        ), ex, state))
        self.assertEqual([tuple(a["pos"]) for op, a in world.calls if op == "dig"], [(0, 61, 0), west_cut])
        self.assertEqual(world.blocks[east_cut], "stone")
        self.assertEqual(world.st["pos"], [-0.5, 60.0, 0.5])

    def test_does_not_cut_after_equip_while_airborne_or_after_a_world_scope_change(self):
        for change in (
            {"on_ground": False},
            {"dimension": "the_nether"},
            {"last_death": {"t": 1791881333488}},
        ):
            with self.subTest(change=change):
                world = _ReturnWorld(_step_blocks("stone"), {"stone_pickaxe": 1})
                world.st["dimension"] = "overworld"
                ex, state = world.session()
                climb = mine_return._climb_out_stairs(ex, state, max_steps=2)
                self.assertFalse(_run(_after_first_action(climb, lambda: world.st.update(change)), ex, state))
                self.assertEqual(ex.acts, ["equip"])
