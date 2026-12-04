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
from mcagent.skills.mine_return import carve_crafting_table_recess, record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class CraftGearWorksiteTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, {}, clear=True))

    def worksite(self, east_back="andesite"):
        blocks = {(x, y, z): "andesite"
                  for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
                  for y in (64, 65)}
        blocks.update({(0, 63, 0): "andesite", (1, 63, 0): "andesite",
                       (2, 64, 0): east_back, (1, 64, -1): "andesite", (1, 64, 1): "andesite",
                       (0, 64, -1): "cobblestone", (0, 65, -1): "cobblestone"})
        world = RichGridWorld(pos=(0.35, 64, 0.65), blocks=blocks,
                              items={"crafting_table": 1, "cobblestone": 10, "stick": 4, "oak_planks": 3})
        world.st.update(is_day=False, time_of_day=19128, dimension="overworld")
        return world

    def test_night_pickaxe_uses_one_backed_recess_without_opening_the_stair(self):
        world = self.worksite()
        ex, state = world.session()
        plan = RulePlanner().choose(state)
        self.assertEqual((plan.skill.name, plan.skill.args["item"]), ("craft_gear", "stone_pickaxe"))
        with patch.object(world, "dig", wraps=world.dig) as dig:
            drive(plan.skill, ex, state)
        dig.assert_called_once_with([1, 64, 0], collect=False, stop_on=("hurt", "death"))
        self.assertEqual(ex.acts, ["dig", "place", "craft", "craft"])
        self.assertEqual(world.blocks[1, 64, 0], "crafting_table")
        self.assertEqual(world.blocks[0, 64, -1], "cobblestone")
        self.assertEqual(world.blocks[0, 65, -1], "cobblestone")
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("stone_axe"), 1)

    def test_recess_equips_best_pick_before_dig_only_without_a_usable_held_pick(self):
        for held, expected in (
            ({"name": "crafting_table"}, ["equip", "dig"]),
            ({"name": "wooden_pickaxe", "durability": [0, 59]}, ["equip", "dig"]),
            ({"name": "wooden_pickaxe", "durability": [8, 59]}, ["dig"]),
        ):
            with self.subTest(held=held):
                world = self.worksite()
                world.items.update(wooden_pickaxe=1, stone_pickaxe=1)
                with patch.object(world, "inventory", return_value={**world.inventory(), "held": held}):
                    ex, state = world.session()
                    drive(carve_crafting_table_recess(ex, state, state.st, check_safety=lambda: None), ex)
                self.assertEqual(ex.acts, expected)
                self.assertEqual(
                    [request for op, request in world.calls if op == "equip"],
                    [{"item": "stone_pickaxe", "slot": "hand"}] if "equip" in expected else [],
                )
                self.assertNotIn((1, 64, 0), world.blocks)

    def test_recess_does_not_dig_if_equip_left_the_table_in_hand(self):
        world = self.worksite()
        world.items["stone_pickaxe"] = 1
        world.st["held"] = {"name": "crafting_table"}
        ex, state = world.session()
        with patch.object(world, "equip", return_value={"held": world.st["held"]}):
            with self.assertRaisesRegex(Replan, "未确认手持 stone_pickaxe"):
                drive(carve_crafting_table_recess(ex, state, state.st, check_safety=lambda: None), ex)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.blocks[1, 64, 0], "andesite")

    def test_recess_rechecks_backing_after_equipping(self):
        world = self.worksite()
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        equip = world.equip

        def expose_water(*args, **kwargs):
            world.blocks[2, 64, 0] = "water"
            return equip(*args, **kwargs)

        with patch.object(world, "equip", side_effect=expose_water):
            drive(carve_crafting_table_recess(ex, state, state.st, check_safety=lambda: None), ex)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.blocks[1, 64, 0], "andesite")

    def test_unbacked_wall_leaves_night_dispatch_to_shelter_until_conditions_change(self):
        for backing in ("air", "water", "gravel"):
            with self.subTest(backing=backing):
                world = self.worksite(east_back=backing)
                ex, state = world.session()
                planner = RulePlanner()
                opener = planner.choose(state).skill
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(opener, ex, state)
                self.assertEqual(ex.acts, [])
                planner.record_environment_block(opener, blocked.exception, state)

                state.set_status({**state.st, "pos": [0.55, 64, 0.45]})
                self.assertEqual(planner.choose(state).skill.name, "night_shelter")
                self.assertIsNotNone(planner.environment_block(make("craft_gear", {"item": "wooden_pickaxe"}).goal))
                self.assertIsNone(planner.environment_block(make("craft_gear", {"item": "stick"}).goal))

                if backing == "air":
                    state.set_status({**state.st, "is_day": True, "time_of_day": 1000})
                elif backing == "water":
                    state.set_status({**state.st, "pos": [1.5, 64, 0.5]})
                else:
                    world.items["wooden_pickaxe"] = 1
                    state.set_inventory(world.inventory())
                self.assertEqual(planner.choose(state).skill.name, "craft_gear")
                self.assertIsNone(planner.environment_block(opener.goal))
                self.assertIsNone(planner.environment_block(make("craft_gear", {"item": "wooden_pickaxe"}).goal))

    def test_hurt_receipt_after_dig_does_not_place(self):
        world = self.worksite()
        ex, state = world.session()
        with patch.object(world, "dig", return_value={"dug": "andesite", "interrupted_by": "hurt"}):
            with self.assertRaisesRegex(Replan, "hurt"):
                drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("crafting_table"), 1)

    def furnace_worksite(self, stock, *, side_spot=True, table_height=69):
        table = (5, table_height, 0)
        landing = (4.5, table_height, 0.5)
        trail = [landing, (1.5, 64, 0.5)]
        if table_height == 66:
            # A walkable rise, with no need to invent an unobserved climb.
            trail[1:1] = [(3.5, 66, 0.5), (2.5, 65, 0.5)]
        blocks = {
            (0, 63, 0): "stone",
            **{(int(x), y - 1, 0): "stone" for x, y, _ in trail},
            table: "crafting_table",
        }
        if side_spot:
            blocks[(-1, 63, 0)] = "stone"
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

    def narrow_shaft(self, *, backing="stone", trail=True, old_table=True, pick="stone_pickaxe", held=None):
        world = RichGridWorld(
            pos=(0.65, 28, 0.5),
            blocks={
                (0, 27, 0): "stone",
                (1, 28, 0): "stone",  # Only exit: up one step to the east.
                **{(0, y, z): "stone" for y in (28, 29, 30) for z in (-1, 1)},
                (-1, 27, 0): "stone", (-1, 28, 0): "stone", (-1, 29, 0): "stone",
                (-1, 28, -1): "stone", (-1, 28, 1): "stone", (-2, 28, 0): backing,
                (0, 31, 0): "stone",
            },
            items={"cobblestone": 8, "oak_log": 1, **({pick: 1} if pick else {})},
        )
        world.st.update(dimension="overworld", held=held)
        ex, state = world.session()
        if trail:
            record_mine_trail(state, [(7.5, 90, 0.5), (1.5, 29, 0.5), state.pos], scope=state.world_scope())
        if old_table:
            table = (8, 90, 0)
            world.blocks[table] = "crafting_table"
            memo_for(state).record_station("crafting_table", table)
        return world, ex, state

    def deep_furnace_worksite(self, stock, *, head_wall="stone", sealed_head=False):
        old_table = (5, 69, 0)
        blocks = {
            (0, 32, 0): "stone", (1, 33, 0): "stone",  # Exit stair.
            **{(0, y, z): "stone" for y in (33, 34) for z in (-1, 1)},
            (-1, 33, 0): "deepslate", (-1, 34, 0): head_wall,
            old_table: "crafting_table",
        }
        if sealed_head:
            blocks.update({(-2, 34, 0): "deepslate_coal_ore", (-1, 35, 0): "deepslate",
                           (-1, 34, -1): "iron_ore", (-1, 34, 1): "stone"})
        world = RichGridWorld(pos=(0.5, 33, 0.5), blocks=blocks, items={"cobblestone": 8, **stock})
        ex, state = world.session()
        record_mine_trail(state, [(4.5, 69, 0.5), (1.5, 34, 0.5), state.pos], scope=state.world_scope())
        memo_for(state).record_station("crafting_table", old_table)
        return world, ex, state

    def test_underground_furnace_with_local_materials_never_returns_to_high_old_table(self):
        for stock, table_count in (
            ({"crafting_table": 1, "stone_pickaxe": 1}, 1),
            ({"oak_log": 1}, 0),
            ({"oak_log": 1, "stone_pickaxe": 1}, 1),
        ):
            with self.subTest(stock=stock):
                world, ex, state = self.deep_furnace_worksite(stock)
                original = world.blocks.copy()
                with (patch("mcagent.loop.starter_skills.return_to_surface_from_mine") as retreat,
                      self.assertRaises(EnvBlocked) as blocked):
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                retreat.assert_not_called()
                self.assertEqual(blocked.exception.wake_on, "cell_inventory_or_night_changed")
                self.assertEqual(state.pos, [0.5, 33, 0.5])
                self.assertEqual(state.count("crafting_table"), table_count)
                self.assertEqual(world.blocks, original)
                self.assertNotIn("move_to", ex.acts)

    def test_underground_furnace_carves_and_places_at_eye_level_if_foot_site_is_unbacked(self):
        for wall in ("stone", "deepslate", "deepslate_gold_ore"):
            with self.subTest(wall=wall):
                stock = {"crafting_table": 1, "stone_pickaxe": 1}
                if wall == "deepslate_gold_ore":
                    stock["iron_pickaxe"] = 1
                world, ex, state = self.deep_furnace_worksite(stock, head_wall=wall, sealed_head=True)
                inventory = world.inventory
                with patch.object(world, "inventory", side_effect=lambda **kw: {
                    **inventory(**kw), "held": {"name": "stone_pickaxe"},
                }):
                    steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
                local_ops = [step for step in steps if step.get("reason") in (
                    "carve_crafting_table_recess", "craft_gear_local_table",
                )]
                self.assertEqual([(step["op"], step["pos"]) for step in local_ops],
                                 [("dig", [-1, 34, 0]), ("place", [-1, 34, 0])])
                if wall == "deepslate_gold_ore":
                    self.assertEqual((steps[0]["op"], steps[0]["item"]), ("equip", "iron_pickaxe"))
                self.assertEqual(state.count("furnace"), 1)
                self.assertEqual(world.blocks[-1, 33, 0], "deepslate")
                self.assertEqual(world.blocks[1, 33, 0], "stone")
                self.assertNotIn("move_to", ex.acts)

    def test_eye_level_ore_is_not_carved_with_an_inadequate_pick(self):
        world, ex, state = self.deep_furnace_worksite(
            {"crafting_table": 1, "stone_pickaxe": 1}, head_wall="deepslate_gold_ore", sealed_head=True,
        )
        with self.assertRaises(EnvBlocked):
            drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(world.blocks[-1, 34, 0], "deepslate_gold_ore")
        self.assertEqual(ex.acts, [])

    def test_underground_furnace_carves_one_recess_without_returning_or_blocking_stair(self):
        for trail, pick, held in (
            (True, "stone_pickaxe", {"name": "crafting_table"}),
            (False, None, {"name": "iron_pickaxe", "count": 1, "slot": 36}),
        ):
            with self.subTest(trail=trail, pick=pick):
                reset_world_memo()
                world, ex, state = self.narrow_shaft(trail=trail, pick=pick, held=held)
                original = world.blocks.copy()
                with patch.object(world, "dig", wraps=world.dig) as dig:
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual([call.args[0] for call in dig.call_args_list], [[-1, 28, 0], [-1, 28, 0]])
                self.assertEqual([call.kwargs["collect"] for call in dig.call_args_list], [False, True])
                del original[-1, 28, 0]
                self.assertEqual(world.blocks, original)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 1)

    def test_mining_pick_restock_carves_one_recess_and_reclaims_table(self):
        world, ex, state = self.narrow_shaft(
            old_table=False, held={"name": "stone_pickaxe", "durability": [8, 131]},
        )
        world.blocks[0, 30, 0] = "stone"
        world.items.update(oak_log=2, stone_axe=1)
        memo_for(state).set_spawn((7, 90, 0))
        state.set_inventory(world.inventory())
        original = world.blocks.copy()
        recess = (-1, 28, 0)

        steps = drive(CraftGear.for_mining_pick_restock("stone_pickaxe"), ex, state)

        self.assertEqual(
            [(step["op"], tuple(step["pos"])) for step in steps if step["op"] in ("dig", "place")],
            [("dig", recess), ("place", recess), ("dig", recess)],
        )
        self.assertNotIn("move_to", ex.acts)
        del original[recess]
        self.assertEqual(world.blocks, original)
        self.assertEqual(state.count("stone_pickaxe"), 2)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_unsafe_wall_or_insufficient_pick_never_plugs_the_only_exit(self):
        for backing, pick in (("water", "stone_pickaxe"), ("stone", "wooden_pickaxe")):
            with self.subTest(backing=backing, pick=pick):
                world, ex, state = self.narrow_shaft(backing=backing, pick=pick, trail=False, old_table=False)
                original = world.blocks.copy()
                with self.assertRaises(EnvBlocked):
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(world.blocks, original)
                self.assertNotIn("dig", ex.acts)
                self.assertNotIn("place", ex.acts)

    def test_underground_recess_rechecks_damage_and_backing_after_dig(self):
        for change in ("damage", "backing"):
            with self.subTest(change=change):
                world, ex, state = self.narrow_shaft(old_table=False)
                dig = world.dig

                def dig_then_change(*args, **kwargs):
                    result = dig(*args, **kwargs)
                    if change == "damage":
                        world.st["health"] = 19
                    else:
                        world.blocks[-2, 28, 0] = "water"
                    return result

                with patch.object(world, "dig", side_effect=dig_then_change), self.assertRaises(Replan):
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(ex.acts, ["craft", "craft", "equip", "dig"])
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 0)

    def test_dry_side_spot_beats_mine_return_and_does_not_block_trail(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft", "place", "craft"])
        self.assertEqual(steps[-2]["pos"], [-1, 64, 0])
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

        with (self.landing_clock(land),
              patch("mcagent.loop.starter_skills.return_to_surface_from_mine") as retreat):
            steps = drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        retreat.assert_not_called()
        self.assertEqual(ex.acts, ["place", "craft"])
        self.assertEqual(steps[0]["pos"], [-1, 64, 0])
        self.assertEqual(state.count("stone_sword"), 1)

    def test_airborne_night_sword_waits_then_uses_backed_recess(self):
        world = self.worksite()
        world.items["wooden_pickaxe"] = 1
        world.st.update(pos=[0.35, 64.8, 0.65], on_ground=False)
        ex, state = world.session()

        def land(elapsed):
            if elapsed >= 0.15:
                world.st.update(pos=[0.35, 64, 0.65], on_ground=True)

        with self.landing_clock(land):
            steps = drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual(ex.acts, ["equip", "dig", "place", "craft"])
        self.assertEqual(steps[1]["pos"], [1, 64, 0])
        self.assertEqual(world.blocks[1, 64, 0], "crafting_table")
        self.assertEqual(state.count("stone_sword"), 1)

    def test_landing_wait_is_bounded_and_skips_unaffordable_or_unsafe_local_work(self):
        cases = (
            ({"crafting_table": 1}, {}, True),
            ({}, {}, False),
            ({"crafting_table": 1}, {"in_water": True}, False),
            ({"crafting_table": 1}, {"nearest_hostile": {"name": "zombie", "dist": 4}}, False),
        )
        for stock, hazard, should_wait in cases:
            with self.subTest(stock=stock, hazard=hazard):
                world, ex, state = self.furnace_worksite({"stick": 1, **stock})
                world.st.update(on_ground=False, **hazard)
                blocked = (self.assertRaises(EnvBlocked) if stock
                           else self.assertRaisesRegex(Replan, "mine return"))
                with (self.landing_clock(lambda _: None) as elapsed,
                      patch("mcagent.loop.starter_skills.return_to_surface_from_mine",
                            side_effect=Replan("mine return chosen")) as retreat,
                      blocked):
                    drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
                self.assertEqual(retreat.call_count, 0 if stock else 1)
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
        self.assertEqual(ex.acts, ["place", "craft"])
        self.assertEqual(steps[0]["pos"], [-1, 64, 0])
        self.assertEqual(state.count("furnace"), 1)

    def test_leaf_litter_is_cleared_before_trying_old_tables(self):
        spot = [-1, 64, 0]
        blocks = {(x, 63, 0): "dirt" for x in (-1, 0, 1)}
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
        self.assertEqual(edits, [("dig", spot), ("place", spot)])
        self.assertEqual(world.blocks[1, 64, 0], "leaf_litter")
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
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_watchdog_stall_tries_another_observed_table(self):
        first, second = (6, 64, 0), (10, 64, 0)
        world = RichGridWorld(
            blocks={(0, 63, 0): "stone", (9, 63, 0): "stone",
                    first: "crafting_table", second: "crafting_table"},
            items={"oak_planks": 3, "stick": 2, "crafting_table": 1},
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

    def test_unsafe_canopy_worksite_suspends_gear_but_external_stop_is_not_a_path_miss(self):
        for watchdog in (True, False):
            with self.subTest(watchdog=watchdog):
                world = RichGridWorld(
                    blocks={(0, 63, 0): "mangrove_leaves", (1, 63, 0): "mangrove_leaves",
                            (9, 66, 0): "crafting_table"},
                    items={"oak_planks": 3, "stick": 2, "crafting_table": 1},
                )
                ex, state = world.session()
                planner = RulePlanner(target_goal="prep_wooden_pickaxe")
                skill = planner.choose(state).skill
                read_block = world.get_block

                def block(pos):
                    if tuple(pos) == (1, 63, 0):
                        return {"name": "mangrove_leaves", "properties": {"waterlogged": True}}
                    return read_block(pos)

                def stop_move(*args, **kwargs):
                    if watchdog:
                        ex._in_flight_move.stopped = True
                    raise ApiError("interrupted", "Action move_to interrupted by stop", {"cause": "stop"})

                with patch.object(world, "get_block", side_effect=block), \
                        patch.object(world, "move_to", side_effect=stop_move) as approach:
                    with self.assertRaises(EnvBlocked if watchdog else Replan) as stopped:
                        drive(skill, ex, state)
                approach.assert_called_once()
                self.assertEqual(ex.acts, ["move_to"])
                if not watchdog:
                    self.assertNotIsInstance(stopped.exception, EnvBlocked)
                    continue
                planner.record_environment_block(skill, stopped.exception, state)
                recovery = planner.choose(state)
                self.assertEqual(recovery.skill.name, "scout_island")
                self.assertTrue(recovery.environment_recovery)
                world.st["pos"] = [1.5, 64, 1.5]
                world.blocks.update({(1, 63, 1): "stone", (0, 63, 1): "stone"})
                state.set_status(world.status())
                drive(planner.choose(state).skill, ex, state)
                self.assertEqual(state.count("wooden_pickaxe"), 1)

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
                # No placement at the original stance. A failed approach can
                # still leave the bot on a dry landing with a usable side cell.
                blocks = {(x, 63, 0): "dirt" for x in (0, 4, 5)}
                blocks.update(dict.fromkeys(old_tables, "crafting_table"))
                world = RichGridWorld(blocks=blocks, items={"birch_log": 3})
                ex, state = world.session()
                if not scanned:
                    for pos in old_tables:
                        memo_for(state).record_station("crafting_table", pos)
                failures = iter(codes)

                def fail_move(*args, **kwargs):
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
                self.assertEqual(world.blocks[5, 64, 0], "crafting_table")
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
        world.blocks[0, 64, -1] = "crafting_table"
        drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(state.count("furnace"), 1)

    def test_furnace_returns_to_old_table_if_local_placement_is_unsafe_or_unaffordable(self):
        cases = [
            ({}, True, {}),
            ({"oak_log": 1}, False, {}),
            ({"oak_log": 1}, True, {"nearest_hostile": {"name": "zombie", "dist": 4}}),
            ({"oak_log": 1}, True, {"in_water": True, "submerged": False}),
        ]
        for stock, side_spot, status in cases:
            with self.subTest(stock=stock, side_spot=side_spot, status=status):
                world, ex, state = self.furnace_worksite(stock, side_spot=side_spot, table_height=66)
                world.st.update(status)
                if status.get("in_water"):
                    world.blocks[0, 64, 0] = "water"
                    world.blocks[-1, 64, 0] = "water"
                steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
                if status.get("in_water"):
                    shore = steps.pop(0)
                    self.assertEqual((shore["op"], shore["reason"]), ("move_to", "dry_shore"))
                    self.assertEqual(shore["result"]["pos"], [1.5, 64.0, 0.5])
                self.assertEqual([s["op"] for s in steps], ["move_to", "craft"])
                self.assertEqual(state.pos, [4.5, 66.0, 0.5])
                self.assertEqual(state.count("oak_log"), stock.get("oak_log", 0))
                self.assertEqual(state.count("furnace"), 1)

    def test_changes_during_table_preparation_fall_back_to_the_old_table(self):
        for change in ("support", "clearance", "stance"):
            with self.subTest(change=change):
                world, ex, state = self.furnace_worksite({"oak_log": 1}, table_height=66)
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
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(ex.acts, ["craft", "craft", "move_to", "craft"])
                self.assertEqual(state.pos, [4.5, 66.0, 0.5])
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 1)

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

        def refuse_east(item, pos, **kwargs):
            if pos == [1, 64, 0]:
                raise ApiError("place_failed", "block is still air")
            return place(item, pos, **kwargs)

        with patch.object(world, "place", side_effect=refuse_east) as attempts:
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual([c.args[1] for c in attempts.call_args_list], [[1, 64, 0], [-1, 64, 0]])
        self.assertEqual(ex.acts, ["place", "place", "craft"])
        self.assertEqual(state.count("stone_sword"), 1)
        self.assertEqual(state.count("crafting_table"), 0)
        self.assertNotIn((1, 64, 0), world.blocks)

    def test_no_alternate_suspends_and_excludes_same_site_across_recipes(self):
        world, ex, state = self.sword_worksite()
        with patch.object(world, "place", side_effect=ApiError("place_failed", "block is still air")) as attempts:
            for item in ("stone_sword", "furnace"):
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(make("craft_gear", {"item": item}), ex, state)
                self.assertEqual(blocked.exception.missing_predicate, "crafting_table_worksite")
                world.st["pos"] = [0.55, 64, 0.55]  # No stance-cell change.
            self.assertEqual([c.args[1] for c in attempts.call_args_list], [[1, 64, 0]])
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("cobblestone"), 8)

        world.blocks[1, 63, 1] = "stone"
        world.st["pos"] = [1.5, 64, 1.5]
        drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "place"], [[1, 64, 0]])
        self.assertEqual(state.count("stone_sword"), 1)

    def test_same_site_can_reconsider_failed_cell_after_exclusion_expires(self):
        world, ex, state = self.sword_worksite()
        with patch("mcagent.loop.starter_skills.time") as clock:
            clock.monotonic.return_value = 100.0
            with patch.object(world, "place", side_effect=ApiError("place_failed", "block is still air")):
                with self.assertRaises(EnvBlocked):
                    drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
            clock.monotonic.return_value = 160.0
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "place"], [[1, 64, 0]])
        self.assertEqual(state.count("stone_sword"), 1)

    def test_second_refusal_suspends_even_with_a_third_spot(self):
        world, ex, state = self.sword_worksite((-1, 63, 0), (0, 63, 1))
        with patch.object(world, "place", side_effect=ApiError("place_failed", "block is still air")) as attempts:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "crafting_table_worksite")
        self.assertEqual([c.args[1] for c in attempts.call_args_list], [[1, 64, 0], [-1, 64, 0]])
        self.assertEqual(ex.acts, ["place", "place"])
        self.assertEqual(state.count("crafting_table"), 1)

    def test_place_failed_after_server_placed_table_crafts_without_second_place(self):
        world, ex, state = self.sword_worksite((-1, 63, 0))

        def placed_despite_receipt(item, pos, **kwargs):
            # Change server state without updating the earlier candidate snapshot.
            world.blocks[tuple(pos)] = item
            world.items[item] -= 1
            raise ApiError("place_failed", "block is still air")

        with patch.object(world, "place", side_effect=placed_despite_receipt):
            drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual(ex.acts, ["place", "craft"])
        self.assertEqual(world.blocks[1, 64, 0], "crafting_table")
        self.assertEqual(state.count("stone_sword"), 1)
        self.assertEqual(state.count("crafting_table"), 0)

    def test_alternate_must_not_plug_the_only_dry_exit(self):
        world, ex, state = self.sword_worksite((-1, 63, 0))
        world.blocks[1, 65, 0] = "stone"  # East is a one-block alcove; west is the only dry exit.
        with patch.object(world, "place", side_effect=ApiError("place_failed", "block is still air")) as attempts:
            with self.assertRaises(EnvBlocked):
                drive(make("craft_gear", {"item": "stone_sword"}), ex, state)
        self.assertEqual([c.args[1] for c in attempts.call_args_list], [[1, 64, 0]])
        self.assertEqual(ex.acts, ["place"])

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
