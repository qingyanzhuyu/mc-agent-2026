import unittest
from unittest.mock import patch

from mcagent.loop.diamond_push import next_core_gear_upgrade
from mcagent.loop.policy import RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import EnvBlocked
from mcagent.skills import make
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.iron_lava import try_fill_mine_lava
from mcagent.skills.testing import drive
from test_diamond_push import state_with
from test_iron import LavaFixture
from test_ore_ledger_long_mine import TripWorld


class IronOrderAndReserveTests(unittest.TestCase):
    def test_one_iron_ingot_funds_shield_only_after_two_buckets(self):
        for picks in (
            (("iron_pickaxe", 63),),
            (("iron_pickaxe", 200),),
            (("iron_pickaxe", 62), ("stone_pickaxe", 8)),
            (("diamond_pickaxe", 200),),
        ):
            with self.subTest(picks=picks):
                planner = RulePlanner()
                shield = make("craft_iron_gear", {"item": "shield"})
                state = state_with(*picks, iron_ingot=1, oak_planks=6, water_bucket=1)
                self.assertIsNone(next_core_gear_upgrade(state, set()))
                self.assertFalse(shield.can_start(state))
                state = state_with(*picks, iron_ingot=1, oak_planks=6, water_bucket=1, lava_bucket=1)
                plan = next_core_gear_upgrade(state, set())
                self.assertEqual(plan[:2], ("craft_iron_gear", {"item": "shield"}))
                self.assertTrue(planner._materials_ready(shield, state))

    def test_funded_first_helmet_precedes_buckets_and_shield(self):
        for ingots, shield, gear, expected in (
            (3, 1, {}, "bucket"),
            (4, 1, {"bucket": 1}, "bucket"),
            (5, 1, {"bucket": 1}, "iron_helmet"),
            (4, 1, {"lava_bucket": 1, "armor": {"head": "iron_helmet"}}, "bucket"),
            (8, 0, {"bucket": 1, "water_bucket": 1}, "iron_helmet"),
            (5, 1, {"bucket": 1, "water_bucket": 1}, "iron_helmet"),
        ):
            with self.subTest(ingots=ingots, shield=shield, gear=gear):
                state = state_with(("iron_pickaxe", 200), iron_ingot=ingots, oak_planks=6, shield=shield, **gear)
                plan = next_core_gear_upgrade(state, set())
                self.assertEqual(plan[1]["item"] if plan else None, expected)
                if plan:
                    self.assertTrue(RulePlanner()._materials_ready(make(*plan[:2]), state))

    def test_exact_ingredients_remain_reserved_for_first_or_emergency_iron_pick(self):
        for picks in ((), (("iron_pickaxe", 62),)):
            with self.subTest(picks=picks):
                state = state_with(*picks, iron_ingot=3, stick=2, oak_planks=6)
                planner = RulePlanner()
                self.assertIsNone(next_core_gear_upgrade(state, set()))
                self.assertFalse(planner._materials_ready(make("craft_iron_gear", {"item": "bucket"}), state))
                self.assertFalse(planner._materials_ready(make("craft_iron_gear", {"item": "shield"}), state))
                self.assertTrue(planner._materials_ready(make("craft_iron_gear", {"item": "iron_pickaxe"}), state))

    def test_y12_with_no_exposed_iron_reaches_the_second_rib_group(self):
        ore = (3, 12, 5)
        world = TripWorld(y=12, items={"stone_pickaxe": 1}, exposed_after={ore: (3, 12, 4)})
        world.blocks = {(x, y, z): "stone" for x in range(-2, 8) for y in range(11, 15)
                        for z in range(-18, 19)}
        for x in (-1, 0):
            for y in (12, 13):
                del world.blocks[x, y, 0]
        world.blocks[ore] = "iron_ore"
        ex, state = world.session()
        skill = SmeltIron(count=12)
        hits = []

        def prospect():
            hits.extend((yield from skill._prospect(
                ex, state, _OreExclusions(), in_reach_only=True, checked_wide_shallow=True,
            )))

        drive(prospect(), ex, max_steps=400)
        self.assertIn(list(ore), hits)
        self.assertIn((0, 12, 16), [tuple(args["pos"]) for op, args in world.calls if op == "dig"])
        self.assertEqual(state.pos[1], 12)

    def test_underground_low_pick_wear_crafts_stone_pick_before_branch_cuts(self):
        ore = (0, 12, 3)
        world = TripWorld(y=12, uses=25, items={"stone_pickaxe": 1, "cobblestone": 3, "stick": 2,
                                                "iron_ingot": 3}, exposed_after={ore: (0, 12, 2)})
        world.blocks = {(x, y, z): "stone" for x in range(-2, 3) for y in range(11, 15)
                        for z in range(-2, 5)}
        for cell in ((0, 12, 0), (0, 13, 0), (-1, 13, 0)):
            del world.blocks[cell]
        world.blocks[(-1, 12, 0)] = "crafting_table"
        world.blocks[ore] = "iron_ore"
        ex, state = world.session()
        book = ReservationBook()
        bind_reservation_book(state, book)
        skill = SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        hits = []

        def prospect():
            hits.extend((yield from skill._prospect(
                ex, state, _OreExclusions(), in_reach_only=True, checked_wide_shallow=True,
            )))

        with patch.object(skill, "_trip_reserve", return_value=30):
            drive(prospect(), ex)
        self.assertEqual(hits, [list(ore)])
        self.assertLess(ex.acts.index("craft"), ex.acts.index("dig"))
        self.assertEqual(state.count("stone_pickaxe"), 2)
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assertEqual(state.count("stick"), 0)

    def test_exhausted_local_ribs_do_not_trigger_automatic_surface_return(self):
        world = TripWorld(y=12, items={"stone_pickaxe": 1})
        world.blocks = {(0, 11, 0): "stone", (0, 14, 0): "stone"}
        ex, state = world.session()
        with patch("mcagent.skills.iron.return_to_surface_from_mine",
                   side_effect=AssertionError("local miss is not a retreat")):
            with self.assertRaisesRegex(EnvBlocked, "暴露铁矿"):
                drive(SmeltIron(count=12), ex, state)
        self.assertEqual(state.pos[1], 12)

    def test_opportunistic_lava_requires_a_safe_source_and_can_reserve_one_empty_for_water(self):
        for level, support, empty, water, reserve, expected in (
            (0, True, 1, 0, False, True),
            (4, True, 1, 0, False, False),
            (0, False, 1, 0, False, False),
            (0, True, 1, 0, True, False),
            (0, True, 2, 0, True, True),
            (0, True, 1, 1, True, True),
        ):
            with self.subTest(level=level, support=support, empty=empty, water=water, reserve=reserve):
                world = LavaFixture(level=level, support=False, items={"bucket": empty, "water_bucket": water})
                if not support:
                    world.blocks.pop((0, 63, 0))

                def collect(fixture, *, pos, item, **_):
                    self.assertEqual(pos, list(fixture.source))
                    self.assertEqual(item, "bucket")
                    fixture.items.update(bucket=empty - 1, lava_bucket=1)
                    fixture.blocks.pop(fixture.source)
                    return {"changed": True}

                if expected:
                    world.queue("interact", collect)
                    world.queue("advancements", {"ready": True, "advancements": []})
                ex, state = world.session()
                drive(try_fill_mine_lava(ex, state, state.st, reserve_for_water=reserve), ex)
                self.assertEqual(state.count("lava_bucket"), int(expected))
                self.assertEqual(state.count("bucket"), empty - int(expected))
                self.assertEqual(state.count("water_bucket"), water)
                self.assertEqual(world.source not in world.blocks, expected)
                self.assertEqual(ex.acts, ["interact"] if expected else [])
