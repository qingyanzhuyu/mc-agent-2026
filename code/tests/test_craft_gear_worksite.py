"""CraftGear worksite selection, preparation and night safety."""
from contextlib import contextmanager
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import RulePlanner, reset_world_memo
from mcagent.loop.starter_skills import CraftGear, CraftTableStanceBlocked
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from mcagent.skills.workstations import TempStationUnavailable
from tests.test_loop_soak import RichGridWorld


class _ExcavationWorld(RichGridWorld):
    def dig(self, pos, collect=True, *, stop_on=None, tool=None):
        if tool is not None:
            self._need(tool)
        return {**super().dig(pos, collect=collect, stop_on=stop_on), "tool": tool}


class CraftGearWorksiteTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, {}, clear=True))

    def night_worksite(self):
        blocks = {(x, y, z): "andesite"
                  for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
                  for y in (64, 65)}
        blocks.update({(0, 63, 0): "andesite", (1, 63, 0): "andesite",
                       (2, 64, 0): "andesite", (1, 64, -1): "andesite", (1, 64, 1): "andesite",
                       (0, 64, -1): "cobblestone", (0, 65, -1): "cobblestone"})
        world = RichGridWorld(pos=(0.35, 64, 0.65), blocks=blocks,
                              items={"crafting_table": 1, "cobblestone": 10, "stick": 4, "oak_planks": 3})
        world.st.update(is_day=False, time_of_day=19128, dimension="overworld")
        return world

    def test_night_pickaxe_batches_with_axe_and_reclaims_table(self):
        world = self.night_worksite()
        ex, state = world.session()
        plan = RulePlanner().choose(state)
        self.assertEqual((plan.skill.name, plan.skill.args["item"]), ("craft_gear", "stone_pickaxe"))
        steps = drive(plan.skill, ex, state)
        placed, = (s for s in steps if s["op"] == "place")
        self.assertEqual(ex.acts, ["place", "craft", "craft", "dig"])
        self.assertEqual(steps[-1]["pos"], placed["pos"])
        self.assertNotIn(tuple(placed["pos"]), world.blocks)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(world.blocks[0, 64, -1], "cobblestone")
        self.assertEqual(world.blocks[0, 65, -1], "cobblestone")
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("stone_axe"), 1)

    def furnace_worksite(self, stock, *, table_height=69):
        table = (5, table_height, 0)
        landing = (4.5, table_height, 0.5)
        trail = [landing, (1.5, 64, 0.5)]
        if table_height == 66:
            # A walkable rise, with no need to invent an unobserved climb.
            trail[1:1] = [(3.5, 66, 0.5), (2.5, 65, 0.5)]
        blocks = {
            (0, 63, 0): "stone", (-1, 63, 0): "stone",
            **{(int(x), y - 1, 0): "stone" for x, y, _ in trail},
            table: "crafting_table",
        }
        world = RichGridWorld(blocks=blocks, items={"cobblestone": 8, **stock})
        world.st["dimension"] = "overworld"
        move_to = world.move_to

        def move_to_table(*args, pos, **kwargs):
            # A range-2 approach ends on the dry landing, not inside the table.
            dest = landing if tuple(pos) == table else pos
            result = move_to(*args, pos=dest, **kwargs)
            if tuple(dest) == trail[-1]:
                world.st["in_water"] = False
            return result

        world.move_to = move_to_table
        ex, state = world.session()
        record_mine_trail(state, trail, scope=state.world_scope())
        return world, ex, state

    def closed_worksite(self, *, wall="deepslate", pick="stone_pickaxe"):
        # Only the bot's two cells and one excavatable wall face are inside reach.
        blocks = {(x, y, z): "bedrock" for x in range(-4, 5)
                  for y in range(60, 71) for z in range(-4, 5)}
        for y in (64, 65):
            del blocks[0, y, 0]
        blocks[1, 65, 0] = wall
        world = _ExcavationWorld(
            blocks=blocks, items={"cobblestone": 8, "crafting_table": 1, pick: 1},
        )
        return world, *world.session()

    def test_recess_dig_sends_adequate_tool_in_the_request(self):
        for wall, pick in (("deepslate", "stone_pickaxe"), ("deepslate_gold_ore", "iron_pickaxe")):
            with self.subTest(wall=wall, pick=pick):
                world, ex, state = self.closed_worksite(wall=wall, pick=pick)
                with patch.object(world, "dig", wraps=world.dig) as dig:
                    steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
                cut, placed, crafted, packed = steps
                self.assertEqual(ex.acts, ["dig", "place", "craft", "dig"])
                self.assertEqual(cut["result"]["tool"], pick)
                self.assertEqual(cut["pos"], [1, 65, 0])
                self.assertEqual(cut["pos"], placed["pos"])
                self.assertEqual(packed["pos"], placed["pos"])
                self.assertEqual(crafted["item"], "furnace")
                self.assertFalse(dig.call_args_list[0].kwargs["collect"])
                self.assertTrue(dig.call_args_list[1].kwargs["collect"])
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 1)
                self.assertNotIn(tuple(placed["pos"]), world.blocks)

    def test_mining_pick_restock_carves_one_recess_and_reclaims_table(self):
        blocks = {(x, y, z): "stone" for x in range(-4, 5)
                  for y in range(24, 35) for z in range(-4, 5)}
        del blocks[0, 28, 0], blocks[0, 29, 0]

        class WornPickWorld(_ExcavationWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for stack in inv["items"]:
                    if stack["name"] == "stone_pickaxe" and stack["count"] == 1:
                        stack["durability_used"] = 123  # 8 of 131 uses left
                return inv

        world = WornPickWorld(
            pos=(0.5, 28, 0.5), blocks=blocks, items={"stone_pickaxe": 1, "oak_log": 2, "cobblestone": 3},
        )
        ex, state = world.session()
        steps = drive(CraftGear.for_mining_pick_restock("stone_pickaxe"), ex, state)

        cut, placed, crafted, packed = (
            step for step in steps if step["op"] in ("dig", "place") or step.get("item") == "stone_pickaxe"
        )
        self.assertEqual([step["op"] for step in (cut, placed, crafted, packed)], ["dig", "place", "craft", "dig"])
        x, y, z = recess = tuple(cut["pos"])
        self.assertEqual(abs(x) + abs(z), 1)
        self.assertIn(y, (28, 29))
        self.assertEqual(cut["pos"], placed["pos"])
        self.assertEqual(placed["pos"], packed["pos"])
        self.assertEqual(placed["item"], "crafting_table")
        self.assertEqual(cut["result"]["tool"], "stone_pickaxe")
        self.assertNotIn("move_to", ex.acts)
        del blocks[recess]
        self.assertEqual(world.blocks, blocks)
        self.assertEqual(state.count("stone_pickaxe"), 2)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_recess_declines_a_wet_or_unharvestable_wall(self):
        for rock, backing in (("deepslate_gold_ore", "bedrock"), ("deepslate", "water")):
            with self.subTest(rock=rock, backing=backing):
                world, ex, state = self.closed_worksite(wall=rock)
                world.blocks[2, 65, 0] = backing
                with self.assertRaises(TempStationUnavailable):
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(world.blocks[1, 65, 0], rock)
                self.assertEqual(ex.acts, [])

    def test_recess_rechecks_damage_and_backing_after_dig(self):
        for change in ("damage", "backing", "hurt_receipt"):
            with self.subTest(change=change):
                world, ex, state = self.closed_worksite()
                dig = world.dig

                def dig_then_change(pos, *args, **kwargs):
                    result = dig(pos, *args, **kwargs)
                    if change == "damage":
                        world.st["health"] -= 1
                    elif change == "backing":
                        x, y, z = pos
                        world.blocks[x + 1, y, z] = "water"
                    else:
                        result["interrupted_by"] = "hurt"
                    return result

                with patch.object(world, "dig", side_effect=dig_then_change), self.assertRaises(Replan):
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(ex.acts, ["dig"])
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 0)

    def test_dry_local_worksite_beats_mine_return_and_reopens_the_trail(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft", "place", "craft", "dig"])
        self.assertEqual(steps[-1]["pos"], steps[2]["pos"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn((1, 64, 0), world.blocks)
        self.assertEqual(state.count("furnace"), 1)

    @contextmanager
    def landing_clock(self, on_tick):
        with patch("mcagent.loop.starter_skills.time") as clock:
            elapsed = 0.0
            clock.monotonic.side_effect = lambda: 100.0 + elapsed

            def sleep(delay):
                nonlocal elapsed
                elapsed += delay
                on_tick(elapsed)

            clock.sleep.side_effect = sleep
            yield lambda: elapsed

    def test_airborne_mine_sword_waits_then_places_beside_landing_instead_of_returning(self):
        world, ex, state = self.furnace_worksite({"crafting_table": 1, "stick": 1})
        world.st.update(pos=[0.5, 64.9, 0.5], on_ground=False)

        def land(elapsed):
            if elapsed >= 0.15:
                world.st.update(pos=[0.5, 64, 0.5], on_ground=True)

        with (self.landing_clock(land) as elapsed,
              patch("mcagent.loop.starter_skills.return_to_surface_from_mine") as retreat):
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        retreat.assert_not_called()
        self.assertGreaterEqual(elapsed(), 0.15)
        self.assertEqual(ex.acts, ["place", "craft", "dig"])
        self.assertEqual(state.count("stone_sword"), 1)

    def test_airborne_night_sword_waits_then_uses_temporary_table(self):
        world = self.night_worksite()
        world.st.update(pos=[0.35, 64.8, 0.65], on_ground=False)
        ex, state = world.session()

        def land(elapsed):
            if elapsed >= 0.15:
                world.st.update(pos=[0.35, 64, 0.65], on_ground=True)

        with self.landing_clock(land) as elapsed:
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertGreaterEqual(elapsed(), 0.15)
        self.assertEqual(ex.acts, ["place", "craft", "dig"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_sword"), 1)

    def test_landing_wait_is_bounded_and_skips_unaffordable_or_unsafe_local_work(self):
        cases = (
            ({"crafting_table": 1}, {}, True),
            ({}, {}, False),
            ({"crafting_table": 1}, {"in_water": True}, False),
            ({"crafting_table": 1}, {"nearest_hostile": {"name": "zombie", "dist": 3}}, False),
        )
        for stock, hazard, should_wait in cases:
            with self.subTest(stock=stock, hazard=hazard):
                world = RichGridWorld(
                    blocks={(0, 63, 0): "stone", (1, 63, 0): "stone"},
                    items={"cobblestone": 2, "stick": 1, **stock},
                )
                world.st.update(on_ground=False, **hazard)
                ex, state = world.session()
                with self.landing_clock(lambda _: None) as elapsed, self.assertRaises(Replan):
                    drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
                self.assertEqual(state.count("crafting_table"), stock.get("crafting_table", 0))
                self.assertEqual(ex.acts, [])
                if should_wait:
                    self.assertAlmostEqual(elapsed(), 0.6, delta=0.11)
                else:
                    self.assertEqual(elapsed(), 0)

    def test_floating_by_a_shore_table_without_dry_footing_suspends_before_preparing(self):
        for wet in ("in_water", "submerged"):
            with self.subTest(wet=wet):
                world = RichGridWorld(
                    pos=(0.5, 62.4, 0.5),
                    blocks={(0, 62, 0): "water", (2, 63, 0): "crafting_table", (4, 63, 0): "crafting_table"},
                    items={"oak_log": 2},
                )
                world.st.update({wet: True, "on_ground": False})
                ex, state = world.session()
                events = []
                ex.on_reach_fallback = events.append
                with self.assertRaises(CraftTableStanceBlocked) as blocked:
                    drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
                self.assertEqual(blocked.exception.wake_on, "cell_inventory_or_night_changed")
                self.assertEqual([event["target"] for event in events if event["stage"] == "shore"], [[2, 63, 0]])
                self.assertFalse(memo_for(state).is_blocked((2, 63, 0), category="station"))
                self.assertNotIn("craft", ex.acts)

    def test_floating_near_a_table_uses_an_observed_dry_landing_first(self):
        table = (2, 63, 0)
        landing = (1.5, 63.0, 0.5)
        world = RichGridWorld(
            pos=(0.5, 62.4, 0.5),
            blocks={(0, 62, 0): "water", (1, 62, 0): "dirt", table: "crafting_table"},
            items={"cobblestone": 8},
        )
        world.st.update(in_water=True, on_ground=False)
        ex, state = world.session()
        move_to = world.move_to

        def land(*args, pos, **kwargs):
            result = move_to(*args, pos=pos, **kwargs)
            if tuple(pos) == landing:
                world.st.update(in_water=False, submerged=False, on_ground=True)
            return result

        with patch.object(world, "move_to", side_effect=land):
            steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual([step["op"] for step in steps], ["move_to", "craft"])
        self.assertEqual(steps[0]["reason"], "dry_shore")
        self.assertEqual(tuple(state.pos), landing)
        self.assertEqual(state.count("furnace"), 1)

    def test_wetting_during_preparation_suspends_before_using_the_table(self):
        world = RichGridWorld(
            blocks={(0, 63, 0): "dirt", (2, 64, 0): "crafting_table"}, items={"oak_planks": 5},
        )
        ex, state = world.session()
        craft = world.craft

        def craft_then_wet(item, *args, **kwargs):
            result = craft(item, *args, **kwargs)
            world.st.update(in_water=True, on_ground=False)
            return result

        with (self.landing_clock(lambda _: None),
              patch.object(world, "craft", side_effect=craft_then_wet),
              self.assertRaises(CraftTableStanceBlocked) as blocked):
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        self.assertEqual(blocked.exception.retry_at, 160.0)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("wooden_pickaxe"), 0)

    def test_scanned_canopy_tables_stop_after_two_watchdog_stalls_without_local_materials(self):
        tables = [(x, 65, 0) for x in (7, 8, 9, 10, 11)]
        world = RichGridWorld(
            blocks={(0, 63, 0): "dirt", **dict.fromkeys(tables, "crafting_table")},
            items={"oak_planks": 3, "stick": 2},
        )
        ex, state = world.session()

        def stop_move(*args, **kwargs):
            ex._in_flight_move.stopped = True
            raise ApiError("interrupted", "Action move_to interrupted by stop", {"cause": "stop"})

        with (patch.object(world, "move_to", side_effect=stop_move) as approaches,
              self.assertRaises(CraftTableStanceBlocked)):
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        self.assertEqual([tuple(call.kwargs["pos"]) for call in approaches.call_args_list], tables[:2])
        self.assertEqual(ex.acts, ["move_to", "move_to"])

    def test_scanned_steep_tables_also_exhaust_the_approach_budget_without_local_materials(self):
        tables = [(x, 73, 0) for x in (3, 4, 5, 6, 7)]
        world = RichGridWorld(
            blocks={(0, 63, 0): "dirt", **dict.fromkeys(tables, "crafting_table")},
            items={"oak_planks": 3, "stick": 2},
        )
        ex, state = world.session()
        events = []
        ex.on_reach_fallback = events.append
        with self.assertRaises(CraftTableStanceBlocked):
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        self.assertEqual([tuple(event["target"]) for event in events if event["stage"] == "unreachable"], tables[:2])
        self.assertEqual(ex.acts, [])

    def test_hazard_on_landing_cancels_local_work(self):
        world, ex, state = self.furnace_worksite({"crafting_table": 1, "stick": 1})
        world.st["on_ground"] = False
        with (self.landing_clock(lambda _: world.st.update(on_ground=True, in_lava=True)),
              self.assertRaisesRegex(Replan, "等待落地")):
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("crafting_table"), 1)

    def test_carried_table_can_use_safe_air_where_a_remembered_table_is_gone(self):
        world, ex, state = self.furnace_worksite({"crafting_table": 1})
        memo_for(state).record_station("crafting_table", [-1, 64, 0])
        steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["place", "craft", "dig"])
        self.assertEqual(steps[0]["pos"], steps[-1]["pos"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("furnace"), 1)

    def test_leaf_litter_is_cleared_before_trying_old_tables(self):
        spot = [-1, 64, 0]
        blocks = {(x, y, z): "bedrock" for x in range(-4, 5)
                  for y in range(60, 71) for z in range(-4, 5)}
        for y in (64, 65):
            del blocks[0, y, 0]
        blocks.update({tuple(spot): "leaf_litter", (1, 64, 0): "leaf_litter"})
        old_tables = [(20, 56, 0), (24, 54, 0), (28, 49, 0)]
        blocks.update(dict.fromkeys(old_tables, "crafting_table"))
        world = RichGridWorld(blocks=blocks, items={"birch_log": 3})
        ex, state = world.session()
        record_mine_trail(state, [(2.5, 66, 0.5), (1.5, 64, 0.5)], scope=state.world_scope())
        for pos in old_tables:
            memo_for(state).record_station("crafting_table", pos)

        with patch.object(world, "move_to", side_effect=ApiError("stalled", "old table unreachable")) as move:
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        move.assert_not_called()
        edits = [(op, args["pos"]) for op, args in world.calls if op in ("dig", "place")]
        self.assertEqual(edits, [("dig", spot), ("place", spot), ("dig", spot)])
        self.assertEqual(world.blocks[1, 64, 0], "leaf_litter")
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_wooden_pickaxe_uses_dry_canopy_support_instead_of_walking_to_table(self):
        table = (1, 69, 0)
        world = RichGridWorld(
            pos=(0.1, 69, 0.3),
            blocks={(0, 68, 0): "mangrove_leaves", (1, 68, 0): "mangrove_leaves",
                    (1, 70, 0): "vine", (-9, 71, -5): "crafting_table"},
            items={"mangrove_log": 2, "mangrove_planks": 2, "stick": 5, "crafting_table": 1},
        )
        ex, state = world.session()

        drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)

        self.assertNotIn("move_to", ex.acts)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "place"], [table])
        self.assertEqual(world.blocks[1, 68, 0], "mangrove_leaves")
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn(table, world.blocks)
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_watchdog_stall_tries_another_observed_table(self):
        first, second = (6, 64, 0), (10, 64, 0)
        world = RichGridWorld(
            blocks={(0, 63, 0): "stone", (9, 63, 0): "stone",
                    first: "crafting_table", second: "crafting_table"},
            items={"oak_planks": 3, "stick": 2},
        )
        ex, state = world.session()
        move_to = world.move_to

        def move(*args, pos, **kwargs):
            if tuple(pos) == first:
                # Inject the watchdog's acknowledgement while still running the real Executor.
                ex._in_flight_move.stopped = True
                raise ApiError("interrupted", "Action move_to interrupted by stop", {"cause": "stop"})
            return move_to(*args, pos=(9.5, 64, 0.5), **kwargs)

        with patch.object(world, "move_to", side_effect=move) as approaches:
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        self.assertEqual([tuple(call.kwargs["pos"]) for call in approaches.call_args_list], [first, second])
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_cached_table_approach_suspends_gear_without_repeating_the_move(self):
        table = (6, 64, 0)
        world = RichGridWorld(blocks={(0, 63, 0): "stone", table: "crafting_table"},
                              items={"oak_planks": 3, "stick": 2})
        ex, state = world.session()
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as approaches:
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=table)
            for _ in range(2):
                with self.assertRaises(EnvBlocked):
                    drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        approaches.assert_called_once()
        self.assertTrue(memo_for(state).is_blocked(table, category="station"))
        self.assertEqual(state.count("oak_planks"), 3)

    def test_watchdog_suspends_worksite_but_external_stop_is_not_a_path_miss(self):
        for watchdog in (True, False):
            with self.subTest(watchdog=watchdog):
                table = (9, 66, 0)
                world = RichGridWorld(
                    blocks={(0, 63, 0): "stone", table: "crafting_table"},
                    items={"oak_planks": 3, "stick": 2},
                )
                ex, state = world.session()
                memo_for(state).record_station("crafting_table", table)
                planner = RulePlanner(target_goal="prep_wooden_pickaxe")
                skill = planner.choose(state).skill
                self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "wooden_pickaxe"))

                def stop_move(*args, **kwargs):
                    if watchdog:
                        ex._in_flight_move.stopped = True
                    raise ApiError("interrupted", "Action move_to interrupted by stop", {"cause": "stop"})

                with patch.object(world, "move_to", side_effect=stop_move) as approach:
                    with self.assertRaises(EnvBlocked if watchdog else Replan) as stopped:
                        drive(skill, ex, state)
                approach.assert_called_once()
                self.assertEqual(ex.acts, ["move_to"])
                self.assertEqual(memo_for(state).is_blocked(table, category="station"), watchdog)
                if not watchdog:
                    self.assertNotIsInstance(stopped.exception, EnvBlocked)
                    continue
                planner.record_environment_block(skill, stopped.exception, state)
                recovery = planner.choose(state)
                # Without spare planks, wood is a viable recovery instead of more table approaches.
                self.assertEqual(recovery.skill.name, "gather_wood")
                world.st["pos"] = [1.5, 64, 1.5]
                world.blocks.update({(1, 63, 1): "stone", (0, 63, 1): "stone"})
                world.items["crafting_table"] = 1
                state.set_inventory(world.inventory())
                state.set_status(world.status())
                drive(planner.choose(state).skill, ex, state)
                self.assertEqual(state.count("wooden_pickaxe"), 1)
                self.assertEqual(ex.acts[-3:], ["place", "craft", "dig"])
                self.assertEqual(state.count("crafting_table"), 1)

    def test_old_table_search_ends_on_steep_target_or_second_consecutive_failure(self):
        cases = (
            (False, 54, ("stalled",)),
            (False, 64, ("stalled", "path_not_found")),
            (False, 64, ("timeout", "stalled")),
            (True, 74, ("stalled",)),
            (True, 64, ("timeout", "stalled")),
        )
        for scanned, second_y, codes in cases:
            with self.subTest(scanned=scanned, second_y=second_y, codes=codes):
                if scanned:
                    first_x, second_x, third_x = 13, (10 if second_y == 74 else 14), 15
                else:
                    first_x, second_x, third_x = 20, 24, 28
                old_tables = [(first_x, 64, 0), (second_x, second_y, 0), (third_x, 64, 0)]
                # Isolate the starting support; the x=5 route tread is outside station reach.
                blocks = {(0, 63, 0): "dirt", (0, 62, 0): "water", (5, 63, 0): "dirt"}
                blocks.update({(x, 63, z): "water" for x, z in ((1, 0), (-1, 0), (0, -1), (0, 1))})
                blocks.update(dict.fromkeys(old_tables, "crafting_table"))
                world = RichGridWorld(blocks=blocks, items={"birch_log": 3})
                ex, state = world.session()
                if not scanned:
                    for pos in old_tables:
                        memo_for(state).record_station("crafting_table", pos)
                failures = iter(codes)

                def fail_move(*args, **kwargs):
                    # The failed approach can still leave a dry landing within reach of a fresh site.
                    world.blocks[4, 63, 0] = "dirt"
                    world.invalidate_block_cache()
                    world.st["pos"] = [4.5, 64, 0.5]
                    raise ApiError(next(failures, "stalled"), "old table unreachable")

                with patch.object(world, "move_to", side_effect=fail_move) as move:
                    steps = drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
                attempts = [s for s in steps if s["op"] == "move_to"]
                self.assertEqual(move.call_count, len(codes))
                self.assertEqual([s["error_code"] for s in attempts], list(codes))
                self.assertEqual(
                    [tuple(int(v) for v in s.get("route_target", s["pos"])) for s in attempts],
                    old_tables[:len(codes)],
                )
                self.assertEqual(tuple(move.call_args_list[0].kwargs["pos"]), (5.5, 64, 0.5))
                self.assertLessEqual(move.call_args_list[0].kwargs["timeout"], 8.0)
                if len(codes) == 1:
                    # A steep table bypasses even the reach fallback; it is not a failed station.
                    self.assertFalse(memo_for(state).is_blocked(old_tables[1], category="station"))
                table = next(s for s in steps if s["op"] == "place")
                self.assertEqual(tuple(table["pos"]), tuple(steps[-1]["pos"]))
                self.assertEqual(steps[-1]["op"], "dig")
                self.assertNotIn(tuple(table["pos"]), world.blocks)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_old_table_search_can_use_second_table_when_local_table_is_unaffordable(self):
        old_tables = [(20, 64, 0), (24, 64, 0)]
        blocks = dict.fromkeys(old_tables, "crafting_table")
        blocks.update(dict.fromkeys(((0, 63, 0), (23, 63, 0)), "dirt"))
        world = RichGridWorld(blocks=blocks, items={"birch_planks": 3, "stick": 2})
        ex, state = world.session()
        for pos in old_tables:
            memo_for(state).record_station("crafting_table", pos)
        move_to = world.move_to

        def try_table(*args, pos, **kwargs):
            if tuple(pos) == old_tables[0]:
                raise ApiError("stalled", "old table unreachable")
            return move_to(*args, pos=(23.5, 64, 0.5), **kwargs)

        with patch.object(world, "move_to", side_effect=try_table) as move:
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        self.assertEqual([tuple(call.kwargs["pos"]) for call in move.call_args_list], old_tables)
        self.assertNotIn("place", ex.acts)
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_near_table_still_beats_placing_a_table(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        table = (3, 64, 0)  # Reachable from the current stance without a path.
        world.blocks[table] = "crafting_table"
        drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(state.count("furnace"), 1)

    def test_furnace_without_local_supplies_reuses_old_table_from_dry_land(self):
        for wet in (False, True):
            with self.subTest(wet=wet):
                world, ex, state = self.furnace_worksite({}, table_height=66)
                if wet:
                    world.st.update(in_water=True, submerged=False)
                    world.blocks[0, 64, 0] = "water"
                    world.blocks[-1, 64, 0] = "water"
                steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
                if wet:
                    shore = steps.pop(0)
                    self.assertEqual((shore["op"], shore["reason"]), ("move_to", "dry_shore"))
                    self.assertEqual(shore["result"]["pos"], [1.5, 64.0, 0.5])
                self.assertEqual([s["op"] for s in steps], ["move_to", "craft"])
                self.assertEqual(state.pos, [4.5, 66.0, 0.5])
                self.assertEqual(world.blocks[5, 66, 0], "crafting_table")
                self.assertEqual(state.count("furnace"), 1)

    def test_changes_during_table_preparation_use_a_fresh_worksite(self):
        for change in ("support", "clearance", "stance"):
            with self.subTest(change=change):
                world, ex, state = self.furnace_worksite({"oak_log": 1})
                craft = world.craft

                def craft_then_change(item, *args, **kwargs):
                    result = craft(item, *args, **kwargs)
                    if item == "crafting_table":
                        if change == "support":
                            del world.blocks[-1, 63, 0]
                        elif change == "clearance":
                            world.blocks[-1, 64, 0] = "stone"
                        else:
                            world.st["pos"] = [1.5, 64, 0.5]
                    return result

                with patch.object(world, "craft", side_effect=craft_then_change):
                    steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(ex.acts, ["craft", "craft", "place", "craft", "dig"])
                self.assertNotEqual(steps[2]["pos"], [-1, 64, 0])
                self.assertEqual(steps[2]["pos"], steps[-1]["pos"])
                self.assertNotIn(tuple(steps[2]["pos"]), world.blocks)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 1)

    def test_hostile_at_three_blocks_defers_before_preparing_sticks_or_routing(self):
        world, ex, state = self.furnace_worksite({"crafting_table": 1, "oak_planks": 2}, table_height=66)
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 3}
        with self.assertRaises(TempStationUnavailable) as deferred:
            drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertTrue(deferred.exception.nearby_hostile)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("oak_planks"), 2)

    def test_world_change_during_table_preparation_does_not_use_old_coordinates(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        craft = world.craft

        def craft_then_change_world(item, *args, **kwargs):
            result = craft(item, *args, **kwargs)
            if item == "crafting_table":
                world.st["dimension"] = "the_nether"
            return result

        with patch.object(world, "craft", side_effect=craft_then_change_world), self.assertRaises(Replan):
            drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft"])
        self.assertEqual(state.count("furnace"), 0)

    def sword_worksite(self, *other_floors):
        world = RichGridWorld(
            blocks={p: "stone" for p in ((0, 63, 0), (1, 63, 0), *other_floors)},
            items={"crafting_table": 1, "cobblestone": 8, "stick": 2},
        )
        return world, *world.session()

    def test_place_failed_on_air_uses_one_other_spot_and_crafts_sword(self):
        world, ex, state = self.sword_worksite((-1, 63, 0))
        place = world.place

        attempts = []

        def refuse_first(item, pos, **kwargs):
            attempts.append(tuple(pos))
            if len(attempts) == 1:
                raise ApiError("place_failed", "block is still air")
            return place(item, pos, **kwargs)

        with patch.object(world, "place", side_effect=refuse_first):
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        rejected, accepted = attempts
        self.assertNotEqual(rejected, accepted)
        self.assertNotIn(accepted, world.blocks)
        self.assertEqual(ex.acts, ["place", "place", "craft", "dig"])
        self.assertEqual(state.count("stone_sword"), 1)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_all_rejected_places_leave_materials_for_a_later_attempt(self):
        world, ex, state = self.sword_worksite((-1, 63, 0), (0, 63, 1))
        with patch.object(world, "place", side_effect=ApiError("place_failed", "block is still air")) as attempts:
            with self.assertRaises(TempStationUnavailable):
                drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        tried = [tuple(call.args[1]) for call in attempts.call_args_list]
        self.assertGreaterEqual(len(tried), 3)
        self.assertEqual(len(set(tried)), len(tried))
        self.assertEqual(ex.acts, ["place"] * len(tried))
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("cobblestone"), 8)

        drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual(ex.acts[-3:], ["place", "craft", "dig"])
        self.assertEqual(state.count("stone_sword"), 1)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_place_failed_after_server_placed_table_crafts_without_second_place(self):
        world, ex, state = self.sword_worksite((-1, 63, 0))

        def placed_despite_receipt(item, pos, **kwargs):
            # Change server state without updating the earlier candidate snapshot.
            world.blocks[tuple(pos)] = item
            world.items[item] -= 1
            raise ApiError("place_failed", "block is still air")

        with patch.object(world, "place", side_effect=placed_despite_receipt):
            steps = drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual(ex.acts, ["place", "craft", "dig"])
        self.assertEqual(steps[-1]["pos"], steps[0]["pos"])
        self.assertNotIn(tuple(steps[0]["pos"]), world.blocks)
        self.assertEqual(state.count("stone_sword"), 1)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_hurt_or_missing_table_after_place_never_tries_an_alternate(self):
        for reason in ("interrupted", "lost_health", "consumed"):
            with self.subTest(reason=reason):
                world, ex, state = self.sword_worksite((-1, 63, 0))

                def refuse(item, pos, **kwargs):
                    if reason == "interrupted":
                        raise ApiError("interrupted", "hurt", {"cause": "hurt", "inner_code": "place_failed"})
                    if reason == "lost_health":
                        world.st["health"] -= 1
                    else:
                        world.items[item] -= 1
                    raise ApiError("place_failed", "block is still air")

                with patch.object(world, "place", side_effect=refuse):
                    with self.assertRaises(Replan) as stopped:
                        drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
                self.assertNotIsInstance(stopped.exception, EnvBlocked)
                self.assertEqual(ex.acts, ["place"])
                self.assertEqual(state.count("stone_sword"), 0)
