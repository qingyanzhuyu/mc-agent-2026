"""Offline regression for local bag relief and per-container deposit fuses."""
from copy import deepcopy
import time
from math import dist, floor, pi
import unittest
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.loop.starter_skills import _ensure_wood_space
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.camp_access import observe_camp_deposit_access
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.declutter import DropJunk, drop_junk_in_place, select_junk
from mcagent.skills.diamond import _ensure_ore_space
from mcagent.skills.furnace import _free_slot_for_furnace
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron
from mcagent.skills.ore_ledger import ensure_ore_pickup_space
from mcagent.skills.recipes import clear_craft_slot_before_request
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.t4_quick_exploits import CrafterChain
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.world_memo import memo_for
from mcagent.skills.windows import _output_take_scope
from test_sprint1_camp_base import CampGridWorld, ControlCampGridWorld
from test_terrain_view import _Gateway


class BagWorld(CampGridWorld):
    def __init__(self, stacks, **kwargs):
        super().__init__(**kwargs)
        self.stacks = [
            {"name": name, "count": count, "slot": i, **(fields[0] if fields else {})}
            for i, (name, count, *fields) in enumerate(stacks)
        ]

    def inventory(self):
        return {"items": deepcopy(self.stacks), "empty_slots": 36 - len(self.stacks)}

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.calls.append(("look", {"yaw": yaw, "pitch": pitch}))
        self.st.update(yaw=yaw, pitch=pitch)
        return {"yaw": yaw, "pitch": pitch}

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        left = count
        for stack in self.stacks:
            if stack["name"] == item:
                take = min(left, stack["count"])
                left -= take
                stack["count"] -= take
        if left:
            raise AssertionError(f"Drop exceeded stock of {item} by {left}")
        self.stacks[:] = [stack for stack in self.stacks if stack["count"]]
        return {"inventory": {stack["name"]: stack["count"] for stack in self.stacks}}


class DeclutterTests(unittest.TestCase):
    def test_normal_quotas_limit_mining_byproducts_in_a_full_bag(self):
        _, state = BagWorld([
            *(("raw_copper", 64),) * 5, *(("cobblestone", 64),) * 4,
            ("dirt", 64), ("gravel", 64), ("flint", 64), *(("stone", 64),) * 24,
        ]).session()
        self.assertEqual(dict(select_junk(state)), {
            "raw_copper": 256, "cobblestone": 128, "dirt": 32, "gravel": 32, "flint": 48,
        })

    def test_shared_retention_and_reservations_add_up_and_mixed_names_are_protected(self):
        _, state = BagWorld([
            *(("cobblestone", 64),) * 3, *(("cobbled_deepslate", 64),) * 2,
            ("dirt", 64), ("dirt", 7), ("sand", 64), ("sand", 1),
            ("rotten_flesh", 16), ("oak_sapling", 6), ("birch_sapling", 6),
            ("dandelion", 6), ("poppy", 7), ("tuff", 8),
            ("raw_copper", 32),
            ("oak_leaves", 3, {"custom_name": "souvenir"}), ("oak_leaves", 8),
            ("andesite", 2, {"enchantments": [{"name": "mending", "level": 1}]}),
            ("some_mod_leaves", 64), ("suspicious_sand", 64),
        ]).session()
        book = ReservationBook()
        self.assertTrue(book.reserve(state, "bridge", "cobblestone", 8))
        self.assertTrue(book.reserve(state, "plant", "oak_sapling", 2))
        self.assertTrue(book.reserve(state, "build", "tuff", 8))
        bind_reservation_book(state, book)
        junk = dict(select_junk(state, book))
        self.assertEqual(sum(junk.pop(name, 0) for name in ("cobblestone", "cobbled_deepslate")), 184)
        self.assertEqual(junk, {"dirt": 39, "sand": 1, "rotten_flesh": 8, "birch_sapling": 2,
                                "dandelion": 2, "poppy": 3})
        self.assertEqual(dict(select_junk(state, book, aggressive=True)), {
            "cobblestone": 120, "cobbled_deepslate": 128, "dirt": 55, "sand": 49,
            "raw_copper": 32, "rotten_flesh": 16, "oak_sapling": 4, "birch_sapling": 6,
            "dandelion": 6, "poppy": 7,
        })

    def test_full_bag_emergency_cleanup_frees_real_slots_for_crafter_chain(self):
        world = BagWorld([
            ("cobblestone", 52), ("cobbled_deepslate", 12), ("redstone", 64), ("redstone", 22),
            ("smooth_basalt", 4), ("iron_ingot", 15), ("oak_planks", 32), *(("diamond", 64),) * 29,
        ])
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)
        self.assertEqual(select_junk(state), [])
        self.assertEqual(dict(select_junk(state, aggressive=True)), {
            "smooth_basalt": 4, "cobbled_deepslate": 12, "redstone": 22,
        })

        drive(CrafterChain()._ensure_bag_space(ex, state), ex)

        self.assertGreaterEqual(state.inventory["empty_slots"], 2)
        self.assertEqual(state.count("cobblestone"), 52)
        self.assertEqual(state.count("cobbled_deepslate"), 0)
        self.assertEqual(state.count("redstone"), 64)

    def test_full_bag_keeps_worn_shears_while_dropping_junk(self):
        world = BagWorld([
            ("shears", 1, {"durability": [4, 238]}),
            *(("tuff", 64),) * 4, *(("stone", 64),) * 31,
        ])
        ex, state = world.session()
        drive(DropJunk(), ex, state)
        self.assertEqual(state.count("shears"), 1)
        self.assertEqual(state.count("tuff"), 0)

    def test_emergency_drops_only_replaced_plain_tools_and_keeps_a_working_stone_pick(self):
        _, state = BagWorld([
            ("diamond_pickaxe", 1, {"durability_used": 237}),
            ("wooden_pickaxe", 1, {"durability_used": 26}),
            ("stone_pickaxe", 1, {"durability": [115, 131]}),
            ("stone_pickaxe", 1), ("iron_sword", 1, {"durability_used": 91}),
            ("stone_sword", 1, {"durability_used": 16}),
            ("stone_axe", 1), ("wooden_axe", 1, {"enchantments": [{"name": "mending", "level": 1}]}),
            ("wooden_axe", 1), ("golden_axe", 1, {"custom_name": "Souvenir"}),
        ]).session()
        self.assertEqual(dict(select_junk(state, aggressive=True)), {
            "wooden_pickaxe": 1, "stone_pickaxe": 1, "stone_sword": 1,
        })

    def test_emergency_drops_a_plain_spare_axe_but_not_the_held_one(self):
        world = BagWorld([("stone_axe", 1, {"durability_used": 74}), ("iron_axe", 1)])
        _, state = world.session()
        self.assertEqual(select_junk(state, aggressive=True), [("stone_axe", 1)])

        held = world.inventory()
        held["held"] = held["items"][0]
        state.set_inventory(held)
        self.assertEqual(select_junk(state, aggressive=True), [])

    def test_emergency_keeps_reserved_ore_and_an_entire_reserved_small_stone_group(self):
        _, state = BagWorld([
            ("raw_gold", 14), ("raw_copper", 16), ("lapis_lazuli", 64), ("lapis_lazuli", 36),
            ("cobbled_deepslate", 52), ("cobblestone", 12), ("stone_bricks", 3), ("stone_brick_slab", 2),
        ]).session()
        book = ReservationBook()
        self.assertTrue(book.reserve(state, "smelt", "raw_copper", 5))
        self.assertTrue(book.reserve(state, "bridge", "cobblestone", 1))
        self.assertEqual(dict(select_junk(state, book, aggressive=True)), {
            "raw_gold": 14, "raw_copper": 11, "lapis_lazuli": 36,
            "stone_bricks": 3, "stone_brick_slab": 2,
        })

    def test_full_bag_drops_post_iron_copper_to_sixteen(self):
        world = BagWorld([
            ("iron_pickaxe", 1), *(("raw_copper", 64),) * 5,
            *(("cobblestone", 64),) * 2, ("dirt", 32), *(("stone", 64),) * 27,
        ], pos=(0.5, -1, 0.5))
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)

        drive(drop_junk_in_place(ex, state, target_slots=2), ex)

        self.assertEqual(state.count("raw_copper"), 16)
        self.assertEqual(state.inventory["empty_slots"], 4)
        self.assertEqual(state.count("cobblestone"), 128)
        self.assertEqual(state.count("dirt"), 32)

    def test_raw_copper_carry_quotas_keep_reservations_in_addition(self):
        for gear, carry in (("stone_pickaxe", 64), ("iron_boots", 16)):
            with self.subTest(gear=gear):
                ex, state = BagWorld([
                    (gear, 1), ("raw_copper", 64), ("raw_copper", 64), *(("stone", 64),) * 33,
                ]).session()
                book = ReservationBook()
                self.assertTrue(book.reserve(state, "copper_batch", "raw_copper", 20))
                bind_reservation_book(state, book)

                drive(drop_junk_in_place(ex, state, target_slots=2), ex)

                self.assertEqual(state.count("raw_copper"), carry + 20)

    def test_drop_stops_when_four_slots_are_confirmed(self):
        world = BagWorld([("oak_leaves", 1), ("andesite", 1), ("diorite", 1),
                          ("tuff", 1), ("granite", 1), *(("stone", 64),) * 31])
        ex, state = world.session()
        drive(DropJunk(), ex, state)
        self.assertEqual(ex.acts, ["drop"] * 4)
        self.assertEqual(state.inventory["empty_slots"], 4)
        self.assertEqual(state.count("stone"), 31 * 64)

    def test_full_bag_clears_bulk_before_discarding_four_easily_reabsorbed_items(self):
        ex, state = BagWorld([
            *(("cobblestone", 64),) * 9, ("cobblestone", 24), *(("dirt", 64),) * 2,
            ("diorite", 1), ("granite", 1), ("tuff", 1), ("andesite", 1),
            *(("stone", 64),) * 20,
        ]).session()

        steps = drive(DropJunk(), ex, state)

        self.assertEqual([(step["item"], step["count"]) for step in steps], [("cobblestone", 472)])
        self.assertGreaterEqual(state.inventory["empty_slots"], 4)

    def test_pending_craft_releases_background_shelter_stock_but_keeps_other_reserves(self):
        ex, state = BagWorld([
            *(("cobblestone", 64),) * 9, ("cobblestone", 24), *(("dirt", 64),) * 2,
            ("stick", 2), *(("stone", 64),) * 23,
        ]).session()
        planner = CampaignPlanner(strategy="legacy", target_goal="upgrade_tools")
        book = planner.reservations
        self.assertTrue(book.reserve(state, "skill:camp:shelter:tier1_shelter", "cobblestone", 536))
        self.assertTrue(book.reserve(state, "other_recipe", "cobblestone", 16))
        self.assertNotIn("cobblestone", dict(select_junk(state, book, aggressive=True)))

        planner.select(state, [])

        plan = dict(select_junk(state, aggressive=True))
        self.assertEqual(plan["cobblestone"], 600 - 64 - 16 - 64)
        drive(clear_craft_slot_before_request(ex, state, "stone_pickaxe", state.inventory, can_clear=True), ex)
        self.assertGreaterEqual(state.inventory["empty_slots"], 4)
        self.assertGreaterEqual(state.count("cobblestone"), 64 + 16 + 3)
        self.assertEqual(state.count("stick"), 2)

    def test_shelter_stock_is_unchanged_during_build_focus_or_without_slot_pressure(self):
        for slots, focus, args in (
            (2, "build_spawn_shelter", {"mode": "tier1_shelter"}),
            (3, "craft_gear", {"item": "stone_pickaxe"}),
        ):
            with self.subTest(slots=slots, focus=focus):
                _, state = BagWorld([
                    *(("cobblestone", 64),) * 9, ("stick", 2), *(("stone", 64),) * (26 - slots),
                ]).session()
                planner = CampaignPlanner(mode="focus", focus_skill=focus, focus_args=args)
                book = planner.reservations
                self.assertTrue(book.reserve(state, "build_spawn_shelter", "cobblestone", 512))

                planner.select(state, [])

                self.assertNotIn("cobblestone", dict(select_junk(state, aggressive=True)))

    def test_turns_away_from_wall_before_first_drop(self):
        world = BagWorld(
            [("diorite", 1), ("granite", 1), *(("stone", 64),) * 34],
            blocks={(0, 65, -1): "stone"},
        )
        world.st.update(yaw=0.0, pitch=-0.3)
        ex, state = world.session()

        drive(DropJunk(), ex, state)

        self.assertEqual(world.calls, [
            ("look", {"yaw": pi, "pitch": 0.0}),
            ("drop", {"item": "diorite", "count": 1}),
            ("drop", {"item": "granite", "count": 1}),
        ])

    def test_covered_cleanup_throws_behind_clear_front_without_flipping_on_next_pass(self):
        world = BagWorld(
            [("diorite", 1), ("granite", 1), *(("stone", 64),) * 34],
            pos=(0.5, 24, 0.5), blocks={(0, 26, 0): "stone"},
        )
        world.st["yaw"] = 0.0
        ex, state = world.session()

        drive(drop_junk_in_place(ex, state, target_slots=1), ex)
        drive(drop_junk_in_place(ex, state, target_slots=2, aggressive=True), ex)

        self.assertEqual(world.calls, [
            ("look", {"yaw": pi, "pitch": 0.0}),
            ("drop", {"item": "diorite", "count": 1}),
            ("drop", {"item": "granite", "count": 1}),
        ])
        self.assertEqual(state.inventory["empty_slots"], 2)

    def test_diamond_full_after_pickup_uses_only_a_continuous_supported_escape_lane(self):
        for dx, dz, gap in ((1, 0, False), (0, 1, False), (1, 0, True)):
            with self.subTest(dx=dx, dz=dz, gap=gap):
                blocks = {(dx * i, -54, dz * i): "deepslate" for i in range(4) if not (gap and i == 2)}
                world = BagWorld(
                    [("diorite", 64), *(("stone", 64),) * 35],
                    pos=(0.5, -53, 0.5), blocks=blocks,
                )
                world.st["yaw"] = 0.0
                ex, state = world.session()
                full_bag = deepcopy(world.stacks)
                with patch("mcagent.skills.declutter.monotonic", return_value=100.0) as clock:
                    drive(DropJunk(), ex, state)
                    self.assertEqual(state.inventory["empty_slots"], 1)
                    world.stacks = full_bag
                    state.set_inventory(world.inventory())
                    world.calls.clear()
                    clock.return_value = 102.0

                    if gap:
                        with self.assertRaises(EnvBlocked) as blocked:
                            drive(_ensure_ore_space(ex, state, "diamond", relocate_on_pickup=True), ex)
                        self.assertEqual(blocked.exception.wake_on, "cooldown")
                        self.assertFalse(world.calls)
                    else:
                        drive(_ensure_ore_space(ex, state, "diamond", relocate_on_pickup=True), ex)
                        self.assertEqual([op for op, _ in world.calls if op != "look"],
                                         ["move_to", "move_to", "move_to", "drop"])
                        self.assertEqual(tuple(map(floor, state.pos)), (dx * 3, -53, dz * 3))
                        self.assertGreaterEqual(dist(state.pos, (0.5, -53, 0.5)), 3.0)
                        self.assertEqual(state.inventory["empty_slots"], 1)

    def test_throws_up_the_mine_stairs_after_waiting_for_rotation(self):
        walls = {(0, 64, -1), (0, 65, -1), (-1, 64, 0), (-1, 65, 0),
                 (1, 64, 0), (1, 65, 0), (0, 63, 0), (0, 64, 1), (0, 65, 2)}
        for ceiling, pitch in ((67, 0.60), (66, 0.45)):
            with self.subTest(ceiling=ceiling, pitch=pitch):
                world = BagWorld(
                    [("diorite", 1), ("granite", 1), *(("stone", 64),) * 34],
                    blocks=dict.fromkeys(walls | {(0, ceiling + step, step) for step in range(3)}, "stone"),
                )
                world.st["yaw"] = 0.0
                ex, state = world.session()

                with patch("mcagent.skills.declutter.sleep",
                           side_effect=lambda delay: world.calls.append(("settle", delay))):
                    drive(drop_junk_in_place(ex, state, target_slots=2), ex)

                self.assertEqual(world.calls, [
                    ("look", {"yaw": pi, "pitch": pitch}),
                    ("settle", 0.1),
                    ("drop", {"item": "diorite", "count": 1}),
                    ("drop", {"item": "granite", "count": 1}),
                ])

    def test_throws_down_when_the_second_steps_roof_blocks_a_flat_throw(self):
        world = BagWorld(
            [("diorite", 1), *(("stone", 64),) * 35],
            blocks=dict.fromkeys(((0, 64, 1), (0, 65, 1), (-1, 64, 0), (-1, 65, 0),
                                  (1, 64, 0), (1, 65, 0), (0, 63, 0), (0, 66, 0),
                                  (0, 62, -1), (0, 66, -1), (0, 61, -2), (0, 65, -2)), "stone"),
        )
        world.st["yaw"] = 0.0
        ex, state = world.session()

        with patch("mcagent.skills.declutter.sleep",
                   side_effect=lambda delay: world.calls.append(("settle", delay))):
            drive(drop_junk_in_place(ex, state, target_slots=1), ex)

        self.assertEqual(world.calls, [
            ("look", {"yaw": 0.0, "pitch": -0.35}),
            ("settle", 0.1),
            ("drop", {"item": "diorite", "count": 1}),
        ])

    def test_section_snapshot_prefers_a_flat_side_corridor_to_stairs_behind(self):
        world = BagWorld([("diorite", 1), *(("stone", 64),) * 35], pos=(5.5, 64, 5.5))
        world.st["yaw"] = 0.0
        terrain = _Gateway()
        terrain.blocks.update({(5, 65, 4): "stone", (5, 64, 6): "stone",
                               (5, 65, 7): "stone", (4, 65, 5): "stone"})

        def request(path, body=None, method="POST", timeout=30):
            if path == "look":
                return world.look(**body)
            if path == "drop":
                return world.drop(**body)
            if path == "inventory":
                return world.inventory()
            if path == "status":
                return world.status()
            return terrain(path, body, method, timeout)

        client = Client(Config("http://example.invalid", "", ""), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = request
        _, state = world.session()
        drive(DropJunk(), CountingExecutor(client, state), state)

        self.assertEqual(world.calls, [
            ("look", {"yaw": -pi / 2, "pitch": 0.0}),
            ("drop", {"item": "diorite", "count": 1}),
        ])

    def test_does_not_turn_into_a_one_cell_recess(self):
        world = BagWorld(
            [("diorite", 1), *(("stone", 64),) * 35],
            blocks={(0, 65, -1): "stone", (0, 64, 2): "stone", (0, 66, 1): "stone",
                    (-1, 64, 0): "stone", (-1, 65, 0): "stone",
                    (1, 64, 0): "stone", (1, 65, 0): "stone"},
        )
        world.st["yaw"] = 0.0
        ex, state = world.session()

        drive(DropJunk(), ex, state)

        self.assertEqual(world.calls, [("drop", {"item": "diorite", "count": 1})])

    def test_drop_exhausts_only_allowlisted_surplus_when_four_slots_are_impossible(self):
        world = BagWorld([("tuff", 3), ("rotten_flesh", 12), ("raw_iron", 9),
                          ("gravel", 64), ("bread", 16), *(("stone", 64),) * 31])
        ex, state = world.session()
        drive(DropJunk(), ex, state)
        self.assertEqual([args for op, args in world.calls if op == "drop"], [
            {"item": "tuff", "count": 3}, {"item": "rotten_flesh", "count": 4}, {"item": "gravel", "count": 32},
            {"item": "rotten_flesh", "count": 8}, {"item": "gravel", "count": 24},
        ])
        self.assertEqual(state.inventory["empty_slots"], 2)
        self.assertEqual(state.count("gravel"), 8)
        self.assertFalse(DropJunk().can_start(state))


class AggressiveDeclutterTests(unittest.TestCase):
    def test_drop_junk_is_dispatchable_with_only_emergency_surplus(self):
        ex, state = BagWorld([
            *(("cobblestone", 64),) * 2, ("dirt", 32), ("dandelion", 1), ("wildflowers", 4),
            *(("stone", 64),) * 31,
        ]).session()
        self.assertEqual(state.inventory["empty_slots"], 0)
        self.assertEqual(select_junk(state), [])
        self.assertEqual(DropJunk.blocked(state), "")

        drive(DropJunk(), ex, state)

        self.assertGreaterEqual(state.inventory["empty_slots"], 2)
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(state.count("stone"), 31 * 64)

    def test_full_bag_hunt_requires_space_for_the_prey_meat(self):
        for meat, junk, expected in (
            (("beef", 1), "dandelion", ["drop", "attack"]),
            (("mutton", 64), "dandelion", ["drop", "attack"]),
            (("mutton", 1), "dandelion", ["attack"]),
            (("beef", 1), "raw_iron", []),
        ):
            with self.subTest(meat=meat, junk=junk):
                sheep = dict(id=1, name="sheep", type="passive", pos=[1.5, 64, 0.5])
                world = BagWorld([meat, (junk, 1), *(("stone", 64),) * 34],
                                 blocks={(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
                                 drops=[sheep])
                world.st["is_day"] = True
                ex, state = world.session()
                state.completed_advancements.add("minecraft:husbandry/breed_an_animal")
                before = state.count("mutton")

                def attack(entity_id, *_args, **_kwargs):
                    self.assertEqual(entity_id, sheep["id"])
                    world.drops.remove(sheep)
                    # Script meat pickup at the kill site only if the bag can accept it.
                    for stack in world.stacks:
                        if stack["name"] == "mutton" and stack["count"] < 64:
                            stack["count"] += 1
                            break
                    else:
                        free = set(range(36)) - {stack["slot"] for stack in world.stacks}
                        if free:
                            world.stacks.append({"name": "mutton", "count": 1, "slot": min(free)})
                    return {"killed": True, "hits": 1}

                skill = GatherFood(cook=False, target_restore=192)
                skill.idle_hunt_radius = 8
                with patch.object(world, "attack", attack, create=True):
                    if expected:
                        steps = drive(skill, ex, state)
                        self.assertEqual([step["gained"] for step in steps if step["op"] == "food_hunt_pickup"],
                                         [{"mutton": 1}])
                        self.assertEqual(state.count("mutton"), before + 1)
                    else:
                        with self.assertRaises(Replan):
                            drive(skill, ex, state)
                        self.assertEqual(world.drops, [sheep])
                self.assertEqual(ex.acts, expected)

    def test_sand_gravel_and_flint_use_lower_emergency_quotas(self):
        # Positive quotas retain one stack per item; splitting sand allows a slot to clear.
        world = BagWorld([("sand", 32), ("sand", 32), ("gravel", 32), ("flint", 16),
                          *(("stone", 64),) * 32])
        ex, state = world.session()

        drive(drop_junk_in_place(ex, state, target_slots=2, aggressive=True), ex)

        self.assertEqual(state.inventory["empty_slots"], 1)
        self.assertEqual([state.count(name) for name in ("sand", "gravel", "flint")], [16, 8, 4])

    def test_furnace_clears_only_stock_that_can_free_a_slot(self):
        world = BagWorld([("cobblestone", 64), ("cobblestone", 64), ("gravel", 32),
                          ("sand", 32), ("sand", 32), *(("stone", 64),) * 31])
        ex, state = world.session()

        drive(_free_slot_for_furnace(ex, state, "iron_ingot", _output_take_scope(ex, state), ("sand",)), ex)

        self.assertEqual(state.inventory["empty_slots"], 1)
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(state.count("sand"), 64)
        self.assertEqual(state.count("gravel"), 32)

    def test_ore_and_wood_clear_a_slot_after_ordinary_drops_leave_the_bag_full(self):
        for item in ("raw_iron", "oak_log"):
            with self.subTest(item=item):
                world = BagWorld([("gravel", 64), ("cobblestone", 64), ("cobblestone", 64),
                                  *(("stone", 64),) * 33], blocks={(0, 63, 0): "stone"})
                ex, state = world.session()
                flow = (
                    ensure_ore_pickup_space(ex, state, item, state.st,
                                            epoch=ex._preempt_epoch, scope=state.world_scope())
                    if item == "raw_iron" else _ensure_wood_space(ex, state, item, phase="开砍前")
                )

                steps = drive(flow, ex)

                self.assertEqual((steps[0]["op"], steps[0]["item"], steps[0]["count"]), ("drop", "gravel", 32))
                self.assertEqual(state.inventory["empty_slots"], 1)
                self.assertEqual(state.count("cobblestone"), 64)

    def test_ore_does_not_continue_to_emergency_drops_after_losing_dry_footing(self):
        world = BagWorld([("gravel", 64), ("cobblestone", 64), ("cobblestone", 64),
                          *(("stone", 64),) * 33], blocks={(0, 63, 0): "stone"})
        ex, state = world.session()
        drop = world.drop

        def flood_after_drop(*args, **kwargs):
            receipt = drop(*args, **kwargs)
            world.st.update(in_water=True)
            return receipt

        world.drop = flood_after_drop
        with self.assertRaisesRegex(Replan, "未确认原干地站位"):
            drive(ensure_ore_pickup_space(ex, state, "raw_iron", state.st,
                                          epoch=ex._preempt_epoch, scope=state.world_scope()), ex)

        self.assertEqual(state.count("cobblestone"), 128)


class PickupDispatchTests(unittest.TestCase):
    @staticmethod
    def iron_world(*stock, night=False):
        stacks = [
            ("stone_pickaxe", 1), ("stone_axe", 1), ("stone_sword", 1), ("furnace", 1),
            ("crafting_table", 1), ("oak_log", 8), ("coal", 2), ("cooked_beef", 6),
            *(("cobblestone", 64),) * 17, ("cobbled_deepslate", 64), ("dirt", 64), ("dirt", 18),
            *stock, *(("stone", 64),) * (8 - len(stock)),
        ]
        world = BagWorld(stacks, blocks={(0, 63, 0): "stone", (1, 64, 0): "iron_ore"})
        world.st.update(is_day=not night, time_of_day=16000 if night else 6000)
        return world

    def test_full_bag_clears_before_iron_prospecting_then_resumes(self):
        for night in (False, True):
            with self.subTest(night=night):
                world = self.iron_world(night=night)
                if not night:
                    # No dry shelf, padding anchor in view, or one-cell recess in this pocket.
                    world.blocks.update({(x, y, z): "bedrock" for x in range(-1, 2) for z in range(-1, 2)
                                         if x or z for y in range(63, 67) if (x, y, z) != (1, 64, 0)})
                ex, state = world.session()
                if night:
                    memo_for(state).set_mine_shaft((-2, 66, 0), lowest_y=64, lowest_pos=(0, 64, 0), heading=(1, 0))
                planner = RulePlanner(target_goal=None if night else "smelt_iron", gate_first_iron=night)
                decision = planner.choose(state)
                if not night:
                    self.assertIsInstance(decision.skill, ManageCampChest)
                    self.assertEqual(decision.skill.args["mode"], "field_stash")
                    with self.assertRaisesRegex(EnvBlocked, "野外箱落点") as failed:
                        drive(decision.skill, ex, state)
                    self.assertEqual(ex.acts, [])
                    planner.record_environment_block(decision.skill, failed.exception, state)
                    decision = planner.choose(state)
                self.assertEqual(decision.skill.name, "drop_junk", decision.reason)
                drive(decision.skill, ex, state)
                self.assertGreaterEqual(state.inventory["empty_slots"], 1)
                decision = planner.choose(state)
                self.assertEqual(decision.skill.name, "smelt_iron", decision.reason)
                self.assertFalse(decision.skill.args["collect_only"])

    def test_full_bag_does_not_delay_ready_iron_lease_or_owned_smelting_input(self):
        for stock in (("raw_iron", 3), ("raw_iron_block", 1), ("iron_ingot", 1)):
            with self.subTest(stock=stock):
                _, state = self.iron_world(stock).session()
                collect_only = stock[0] == "iron_ingot"
                if collect_only:
                    lease_book_for(state).register_lease(
                        (2, 64, 0), input_item="raw_iron", count=3, consumer="smelt_iron",
                        ready_at=time.monotonic() - 1,
                    )
                decision = RulePlanner(target_goal="smelt_iron").choose(state)
                self.assertEqual(decision.skill.name, "smelt_iron", decision.reason)
                self.assertEqual(decision.skill.args["collect_only"], collect_only)

    def test_full_bag_diamond_and_wood_dispatch_require_a_partial_matching_stack(self):
        for name, drop, gear in (
            ("mine_diamond", "diamond", [("iron_pickaxe", 1, {"durability": [250, 250]})]),
            ("gather_wood", "birch_log", [("stone_axe", 1)]),
        ):
            for count in ((0, 1) if name == "mine_diamond" else (0, 1, 64)):
                with self.subTest(name=name, count=count):
                    stock = [(drop, count)] if count else []
                    world = BagWorld([
                        *gear, *stock, ("tuff", 1), *(("stone", 64),) * (35 - len(gear) - len(stock)),
                    ])
                    world.st.update(is_day=True, time_of_day=6000)
                    _, state = world.session()
                    decision = CampaignPlanner(mode="focus", focus_skill=name).select(state, [])
                    self.assertEqual(decision.skill.name, name if count == 1 else "drop_junk", decision.reason)

    def test_night_starter_can_gather_wood_after_clearing(self):
        world = BagWorld([("cooked_beef", 6), ("tuff", 1), *(("stone", 64),) * 34])
        world.st.update(is_day=False, time_of_day=16000)
        ex, state = world.session()
        planner = RulePlanner(gate_first_iron=True)
        decision = planner.choose(state)
        self.assertEqual(decision.skill.name, "drop_junk", decision.reason)
        drive(decision.skill, ex, state)
        decision = planner.choose(state)
        self.assertEqual(decision.skill.name, "gather_wood", decision.reason)
        self.assertTrue(decision.skill.args["night_start"])

    def test_iron_execution_keeps_ore_intact_if_refilled_bag_has_no_safe_junk(self):
        world = BagWorld(
            [("stone_pickaxe", 1), ("furnace", 1), ("coal", 1), *(("stone", 64),) * 33],
            blocks={(0, 63, 0): "stone", (1, 64, 0): "iron_ore"},
        )
        world.st.update(is_day=True, time_of_day=6000)
        spare = world.stacks.pop()
        ex, state = world.session()
        decision = RulePlanner(target_goal="smelt_iron").choose(state)
        self.assertIsInstance(decision.skill, SmeltIron)
        world.stacks.append(spare)  # Pickup after planning, before the skill refreshes inventory.
        with self.assertRaises(EnvBlocked) as caught:
            drive(decision.skill, ex, state)
        self.assertEqual(caught.exception.missing_predicate, "iron_pickup_space")
        self.assertEqual(caught.exception.retry_after_s, 30.0)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.get_block((1, 64, 0))["name"], "iron_ore")


class PickupBackoffTests(unittest.TestCase):
    def setUp(self):
        self.world = BagWorld([("diorite", 64), *(("stone", 64),) * 35])
        self.ex, self.state = self.world.session()
        self.full_bag = deepcopy(self.world.stacks)
        self.now = 100.0
        clock = patch("mcagent.skills.declutter.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        drive(DropJunk(), self.ex, self.state)
        self.assertEqual(self.state.inventory["empty_slots"], 1)
        self.now += 2

    def refill(self, *junk):
        self.world.stacks = deepcopy(self.full_bag)
        for stack, item in zip(self.world.stacks, junk):
            stack["name"] = item
        self.state.set_inventory(self.world.inventory())

    def test_pickup_blocks_rule_dispatch_until_moved_three_blocks(self):
        self.refill()
        planner = RulePlanner(min_verified="offline")
        self.assertTrue(DropJunk.blocked(self.state))
        decision = planner.choose_proactive_survival(self.state)
        self.assertNotEqual(getattr(decision.skill if decision else None, "name", None), "drop_junk")

        self.world.st["pos"] = [1.1, 64, 0.5]
        self.state.set_status(self.world.status())
        self.assertTrue(DropJunk.blocked(self.state), "crossing one cell is not a 3m move")
        self.world.st["pos"] = [4.0, 64, 0.5]
        self.state.set_status(self.world.status())
        decision = planner.choose_proactive_survival(self.state)
        self.assertEqual(decision.skill.name, "drop_junk")
        drive(decision.skill, self.ex, self.state)
        self.assertEqual(self.ex.acts, ["drop", "drop"])

    def test_pickup_locks_site_even_with_new_junk_and_survives_changing_item(self):
        self.refill("diorite", "granite")
        self.assertTrue(DropJunk.blocked(self.state))

        self.refill("granite")  # The original pickup is gone, but the site is still locked.
        self.now += 24
        self.assertTrue(DropJunk.blocked(self.state))
        drive(drop_junk_in_place(self.ex, self.state, target_slots=4), self.ex)
        with self.assertRaises(EnvBlocked):  # Ordinary DropJunk's emergency pass must also stay locked.
            drive(DropJunk(), self.ex, self.state)
        self.assertEqual(self.ex.acts, ["drop"])

        self.now += 1
        self.assertFalse(DropJunk.blocked(self.state))
        drive(DropJunk(), self.ex, self.state)
        self.assertEqual([args["item"] for op, args in self.world.calls if op == "drop"],
                         ["diorite", "granite"])

        self.now += 2
        self.refill("granite")
        self.assertTrue(DropJunk.blocked(self.state))
        self.now += 49
        self.assertTrue(DropJunk.blocked(self.state))
        self.now += 1
        self.assertFalse(DropJunk.blocked(self.state))

    def test_wood_frees_a_slot_from_other_junk_during_site_cooldown(self):
        self.refill("diorite", "granite")
        self.world.st["yaw"] = 0.0
        self.world.blocks[(0, 63, 0)] = "stone"
        self.world.stacks[0]["count"] = 1  # Normally selected before granite.
        self.state.set_inventory(self.world.inventory())
        self.assertTrue(DropJunk.blocked(self.state))
        self.now += 12

        with patch("mcagent.skills.declutter.sleep"):
            drive(_ensure_wood_space(self.ex, self.state, "oak_log", phase="开砍前"), self.ex)

        self.assertEqual(self.world.calls[1:], [
            ("look", {"yaw": pi, "pitch": 0.0}),
            ("drop", {"item": "granite", "count": 64}),
        ])
        self.assertEqual(self.state.count("diorite"), 1)
        self.assertEqual(self.state.inventory["empty_slots"], 1)
        self.assertTrue(DropJunk.blocked(self.state))

    def test_emergency_drop_can_become_a_second_cooled_item_without_extending_site_lock(self):
        self.refill("diorite", "granite")
        self.assertTrue(DropJunk.blocked(self.state))
        self.now += 12
        drive(drop_junk_in_place(self.ex, self.state, target_slots=1, aggressive=True), self.ex)
        self.assertEqual(self.state.inventory["empty_slots"], 1)

        self.refill("diorite", "granite")
        self.now += 2
        drive(drop_junk_in_place(self.ex, self.state, target_slots=1, aggressive=True), self.ex)
        self.assertEqual(self.state.inventory["empty_slots"], 0)
        self.assertEqual([args["item"] for op, args in self.world.calls if op == "drop"],
                         ["diorite", "granite"])
        self.now += 11
        self.assertFalse(DropJunk.blocked(self.state))

    def test_after_cooldown_retries_with_flat_turn_and_new_item_first(self):
        self.refill("diorite", "granite", "tuff")
        self.world.st["yaw"] = 0.0
        self.world.stacks[0]["count"] = 1
        self.state.set_inventory(self.world.inventory())
        self.assertTrue(DropJunk.blocked(self.state))
        self.now += 25

        with patch("mcagent.skills.declutter.sleep"):
            drive(drop_junk_in_place(self.ex, self.state, target_slots=2), self.ex)

        self.assertEqual(self.world.calls[1:], [
            ("look", {"yaw": pi, "pitch": 0.0}),
            ("drop", {"item": "granite", "count": 64}),
            ("drop", {"item": "tuff", "count": 64}),
        ])
        self.assertEqual(self.state.inventory["empty_slots"], 2)

    def test_low_roof_keeps_existing_aim_rules_during_emergency_clear(self):
        self.refill("diorite", "granite")
        self.world.st["yaw"] = 0.0
        self.world.blocks[(0, 66, 0)] = "stone"
        self.assertTrue(DropJunk.blocked(self.state))

        with patch("mcagent.skills.declutter.sleep"):
            drive(drop_junk_in_place(self.ex, self.state, target_slots=1, aggressive=True), self.ex)

        self.assertEqual(self.world.calls[1:], [
            ("look", {"yaw": pi, "pitch": 0.0}),
            ("drop", {"item": "granite", "count": 64}),
        ])
        self.assertEqual(self.state.inventory["empty_slots"], 1)

    def test_new_drop_does_not_refresh_an_old_items_pickup_window(self):
        self.now += 38
        self.refill("granite")
        drive(DropJunk(), self.ex, self.state)

        self.now += 5  # 45 s since diorite was dropped, but only 5 s since granite.
        self.refill()
        self.assertFalse(DropJunk.blocked(self.state))

    def test_pending_skill_blocks_if_pickup_refills_bag_before_first_drop(self):
        self.refill("granite")
        skill = DropJunk()
        self.assertTrue(skill.can_start(self.state))
        self.world.stacks[0]["name"] = "diorite"  # Pickup after selection, before dispatch.
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, self.ex, self.state)
        self.assertEqual(caught.exception.wake_on, "cooldown")
        self.assertEqual(caught.exception.retry_after_s, 60.0)
        self.assertEqual(self.state.inventory["empty_slots"], 0)
        self.assertEqual(self.ex.acts, ["drop"])
        self.assertTrue(DropJunk.blocked(self.state))

    def test_pickup_during_turn_stops_the_next_drop(self):
        self.refill("granite")
        self.world.st["yaw"] = 0.0
        self.world.blocks[(0, 65, -1)] = "stone"
        flow = DropJunk().run(self.ex, self.state)
        self.assertEqual(next(flow)["op"], "look")

        self.world.stacks[1]["name"] = "diorite"  # Live pickup, not yet reflected in State.
        with self.assertRaises(EnvBlocked) as caught:
            drive(flow, self.ex)
        self.assertEqual(caught.exception.wake_on, "cooldown")
        self.assertEqual(self.state.inventory["empty_slots"], 0)

        self.assertEqual(self.ex.acts, ["drop"])
        self.assertTrue(DropJunk.blocked(self.state))

    def test_same_cell_pickups_back_off_exponentially_without_sliding(self):
        self.now += 24  # The first observed pickup need not arrive on the first planner check.
        for attempt, delay in enumerate((25, 50, 100, 200, 300, 300), start=1):
            with self.subTest(delay=delay, attempt=attempt):
                self.refill()
                start = self.now
                self.assertTrue(DropJunk.blocked(self.state))
                self.now = start + 1
                self.assertTrue(DropJunk.blocked(self.state))
                self.now = start + delay - 1
                self.assertTrue(DropJunk.blocked(self.state))
                self.assertEqual(self.ex.acts, ["drop"] * attempt)
                self.now = start + delay
                self.assertFalse(DropJunk.blocked(self.state))
                drive(DropJunk(), self.ex, self.state)
                self.now += 2

        self.refill()
        self.assertTrue(DropJunk.blocked(self.state))
        self.world.st["pos"] = [4.0, 64, 0.5]
        self.state.set_status(self.world.status())
        self.assertFalse(DropJunk.blocked(self.state))
        drive(DropJunk(), self.ex, self.state)
        self.now += 2
        self.refill()
        self.assertTrue(DropJunk.blocked(self.state))
        self.now += 25
        self.assertFalse(DropJunk.blocked(self.state))

    def test_same_junk_after_despawn_window_without_prior_pickup_can_be_dropped(self):
        self.now += 300
        self.refill()
        drive(DropJunk(), self.ex, self.state)
        self.assertEqual(self.ex.acts, ["drop", "drop"])

    def test_returning_to_same_dimension_does_not_restore_pickup_backoff(self):
        self.refill()
        self.assertTrue(DropJunk.blocked(self.state))
        self.state.set_status({**self.world.status(), "dimension": "the_nether"})
        self.state.set_status({**self.world.status(), "dimension": "overworld"})
        self.assertFalse(DropJunk.blocked(self.state))


class DepositFuseTests(unittest.TestCase):
    def test_full_bag_without_verified_landing_drops_locally_until_near_chest(self):
        chest = (6, 64, 0)
        world = BagWorld([("leaf_litter", 2), ("oak_leaves", 3), ("diorite", 4), ("calcite", 8),
                          ("iron_ingot", 10), ("raw_iron", 8), ("iron_pickaxe", 1),
                          ("bread", 16), ("flint", 6), *(("stone", 64),) * 27],
                         blocks={chest: "chest"})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        planner = RulePlanner(min_verified="offline")
        observe_camp_deposit_access(ex, state)
        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))

        decision = planner.choose_proactive_survival(state)
        self.assertEqual(decision.skill.name, "drop_junk")
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["drop"] * 4)
        self.assertEqual(state.inventory["empty_slots"], 4)
        self.assertEqual({name: state.count(name) for name in
                          ("iron_ingot", "raw_iron", "iron_pickaxe", "bread", "flint")},
                         {"iron_ingot": 10, "raw_iron": 8, "iron_pickaxe": 1, "bread": 16, "flint": 6})

        world.st["pos"] = [3.5, 64, 0.5]
        state.set_status(world.status())
        observe_camp_deposit_access(ex, state)
        decision = planner.choose_proactive_survival(state)
        self.assertEqual((decision.skill.name, decision.skill.args["mode"]), ("manage_camp_chest", "deposit"))

    def test_deposit_timeout_fuses_after_two_attempts_and_world_generation_wakes_it(self):
        chest = (1, 64, 0)
        world = BagWorld([("iron_ingot", 10)], blocks={chest: "chest"})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        observe_camp_deposit_access(ex, state)
        with patch.object(world, "window_view", side_effect=ApiError("window_timeout", "open timed out")) as view:
            for _ in range(2):
                self.assertTrue(skill.can_start(state))
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(skill, ex, state)
            self.assertFalse(skill.can_start(state))
            self.assertTrue(ManageCampChest.menu_entry(state)[0])
            self.assertEqual(view.call_count, 2)
        state.set_status({**world.status(), "dimension": "the_nether"})
        state.set_status(world.status())
        observe_camp_deposit_access(ex, state)
        self.assertTrue(skill.can_start(state))

    def test_failed_short_landing_still_allows_another_chest_already_in_reach(self):
        chest, other = (4, 64, 0), (0, 64, 2)
        floor = {(x, 63, 0): "stone" for x in range(5)}
        world = ControlCampGridWorld(items={"iron_ingot": 10}, blocks={chest: "chest", **floor})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        observe_camp_deposit_access(ex, state)
        self.assertTrue(skill.can_start(state))
        with patch("mcagent.skills.camp_base._grounded", return_value=False):
            with self.assertRaisesRegex(Replan, "存仓短接近失败"):
                drive(skill, ex, state)
        self.assertEqual([args["ms"] for op, args in world.calls if op == "control" and args["forward"]], [300])
        self.assertNotIn("window/view", ex.acts)
        self.assertFalse(skill.can_start(state))
        world.st["pos"] = [0.5, 64, 0.5]
        state.set_status(world.status())
        world.blocks[other] = "chest"
        world.containers[other] = {}
        memo.set_camp(chest, chests={"bulk": other})
        world.calls.clear()
        drive(skill, ex, state)
        self.assertEqual(world.containers[other], {"iron_ingot": 6})
        self.assertEqual({tuple(args["target"]["pos"]) for op, args in world.calls if op == "window_view"}, {other})

    def test_successful_deposit_breaks_the_failure_streak(self):
        chest = (1, 64, 0)
        world = CampGridWorld(items={"iron_ingot": 10}, blocks={chest: "chest"}, containers={chest: {}})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        for i in range(3):
            with patch.object(world, "window_view", side_effect=ApiError("window_timeout", "open timed out")):
                observe_camp_deposit_access(ex, state)
                self.assertTrue(skill.can_start(state))
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(skill, ex, state)
            if i == 0:
                drive(skill, ex, state)
                self.assertEqual(world.containers[chest]["iron_ingot"], 6)
                world.items["iron_ingot"] = 10
                state.set_inventory(world.inventory())
        self.assertFalse(skill.can_start(state))
