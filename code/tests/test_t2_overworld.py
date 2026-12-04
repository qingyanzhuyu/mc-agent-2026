import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.diamond_push import tactical_fishing_opportunity_reason
from mcagent.loop.policy import RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import t2_overworld
from mcagent.skills.field import DropPickupUnconfirmed
from mcagent.skills.landmark_nav import LandmarkTravelPaused, goto_known_landmark_or_biome
from mcagent.skills.t2_overworld import (
    CatchAquaticMob, HarvestHoneyAndWax, _ensure_campfire_under_nest, _smelt_copper_ingots,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

from test_copper_age_smelting import CopperFurnaceWorld, FURNACE
from test_stage2_overworld import OverworldTestWorld, _flat_floor


class HoneycombPickupTests(unittest.TestCase):
    def test_wax_on_uses_one_confirmed_comb_after_shear_delay_or_pickup_miss(self):
        nest, copper = (2, 66, 0), (2, 64, 2)
        for pickup in ("during_wait", "after_miss", "never"):
            with self.subTest(pickup=pickup):
                world = OverworldTestWorld(
                    blocks=_flat_floor() | {nest: "bee_nest", copper: "copper_block"},
                    items={"shears": 1, "campfire": 1}, honey_levels={nest: 5},
                )
                ex, state = world.session()
                original_interact = world.interact
                sheared = False

                def interact(pos, entity_id, item, *, stop_on=None):
                    nonlocal sheared
                    if item == "shears":
                        sheared = True
                        return {"changed": True}
                    return original_interact(pos, entity_id, item, stop_on=stop_on)

                def settle(seconds):
                    if sheared and seconds == 0.35 and pickup == "during_wait":
                        world.items["honeycomb"] = 1

                def collect(*args, **kwargs):
                    if pickup == "after_miss":
                        world.items["honeycomb"] = 1
                    raise DropPickupUnconfirmed("掉落物未确认拾取")

                skill = HarvestHoneyAndWax(mode="wax_on")
                with (patch.object(world, "interact", side_effect=interact),
                      patch.object(t2_overworld, "time", wraps=t2_overworld.time) as clock,
                      patch.object(t2_overworld, "collect_drops", side_effect=collect) as collect_drops):
                    clock.sleep.side_effect = settle
                    if pickup == "never":
                        with self.assertRaisesRegex(Replan, "剪取蜂巢后未确认获得蜜脾"):
                            drive(skill, ex, state)
                        self.assertEqual(world.blocks[copper], "copper_block")
                    else:
                        drive(skill, ex, state)
                        self.assertEqual(world.blocks[copper], "waxed_copper_block")
                    if pickup == "during_wait":
                        collect_drops.assert_not_called()


class WaxOnSupplyTests(unittest.TestCase):
    def test_wax_on_requires_two_iron_ingots_beyond_the_pick_reserve(self):
        for stock, completed, reserve_book, ready in (
            ({"iron_ingot": 2}, False, False, False),
            ({"iron_ingot": 2}, False, True, False),
            ({"iron_ingot": 4}, False, True, False),
            ({"iron_ingot": 5}, False, True, True),
            ({"iron_ingot": 2, "diamond_pickaxe": 1}, False, True, True),
            ({"iron_ingot": 2}, True, False, True),
            ({"iron_ingot": 2}, True, True, False),
            ({"shears": 1, "iron_ingot": 2}, False, True, True),
            ({"honeycomb": 1}, False, True, True),
        ):
            with self.subTest(stock=stock, completed=completed, reserve_book=reserve_book):
                _, state = OverworldTestWorld(items=stock).session()
                if completed:
                    state.completed_advancements.add("minecraft:story/iron_tools")
                if reserve_book:
                    bind_reservation_book(state, ReservationBook())
                self.assertEqual(HarvestHoneyAndWax.wax_on_supplied(state), ready)

    def test_wax_on_resumes_trial_chambers_route_only_without_local_copper(self):
        nearby, distant = (2, 64, 0), (92, 64, 0)
        for stock, local_block, crafted in (
            ({"copper_block": 1}, None, False),
            ({"copper_ingot": 9}, None, True),
            ({}, nearby, False),
            ({"copper_ingot": 8}, None, False),
        ):
            with self.subTest(stock=stock, local_block=local_block):
                blocks = _flat_floor(x1=96) | {(-2, 64, 0): "crafting_table", distant: "copper_block"}
                if local_block:
                    blocks[local_block] = "copper_block"
                world = OverworldTestWorld(blocks=blocks, items={"honeycomb": 1, "iron_axe": 1, **stock})
                ex, state = world.session()
                skill = HarvestHoneyAndWax(mode="wax_on")
                landmarks = ("trial_chambers", "bee_nest")
                memo_for(state).record_landmark("trial_chambers", distant)
                route = goto_known_landmark_or_biome(ex, state, landmarks, resume_key=skill.goal)
                next(route)
                world.st["health"] -= 5
                with self.assertRaises(LandmarkTravelPaused):
                    next(route)
                world.st.update(pos=[0.5, 64.0, 0.5], health=20)
                world.calls.clear()

                local_copper = bool(local_block or stock.get("copper_block") or crafted)
                with patch.object(t2_overworld, "goto_known_landmark_or_biome",
                                  wraps=goto_known_landmark_or_biome) as travel:
                    drive(skill, ex, state)
                if local_copper:
                    travel.assert_not_called()

                crafts = [args["item"] for op, args in world.calls if op == "craft"]
                self.assertEqual(crafts, ["copper_block"] if crafted else [])
                targets = [tuple(args["pos"]) for op, args in world.calls if op == "place"]
                if local_block or not local_copper:
                    self.assertEqual(targets, [])
                    target = local_block or distant
                else:
                    target, = targets
                self.assertEqual([(args["item"], tuple(args["pos"])) for op, args in world.calls
                                  if op == "interact"], [("honeycomb", target), ("iron_axe", target)])
                self.assertEqual(world.blocks[target], "copper_block")


class TacticalFishingLandmarkTests(unittest.TestCase):
    def test_empty_bucket_is_filled_before_selecting_a_fish(self):
        source, fish_cell = (1, 64, 1), (4, 64, 0)
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [4.5, 64.0, 0.5], "health": 3}
        world = OverworldTestWorld(blocks=_flat_floor() | {source: "water", fish_cell: "water"},
                                   items={"bucket": 1}, entities=[dict(cod, id=10)])
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        interact = world.interact

        def use(pos, entity_id, item, *, stop_on=None):
            if item == "bucket":
                self.assertFalse(any(op == "get_entities" for op, _ in world.calls))
                world.entities = [cod]  # The original fish swam away while filling.
            return interact(pos, entity_id, item, stop_on=stop_on)

        with patch.object(world, "interact", side_effect=use):
            drive(CatchAquaticMob(target="fish", radius=20), ex, state)

        self.assertEqual(ex.acts, ["interact", "interact"])
        self.assertEqual(state.count("cod_bucket"), 1)

    def test_bucket_skips_nearer_flowing_and_unverified_water(self):
        unknown, flowing, source = (1, 64, 0), (0, 64, -1), (2, 64, 1)
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [2.5, 64.0, 1.5]}
        world = OverworldTestWorld(
            blocks=_flat_floor() | {unknown: "water", flowing: "water", source: "water"},
            items={"bucket": 1}, entities=[cod],
        )
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        find_blocks, get_block = world.find_blocks, world.get_block

        def scan(**kwargs):
            result = find_blocks(**kwargs)
            for row in result["blocks"]:
                if tuple(row["pos"]) == source:
                    row["properties"] = {"level": 0}
            return result

        def observe(pos):
            block = get_block(pos)
            if tuple(pos) == unknown:
                block.pop("properties", None)
            elif tuple(pos) == flowing:
                block["properties"] = {"level": 1}
            return block

        with (patch.object(world, "find_blocks", side_effect=scan),
              patch.object(world, "get_block", side_effect=observe)):
            drive(CatchAquaticMob(target="fish", radius=20), ex, state)

        self.assertEqual([tuple(args["pos"]) for op, args in world.calls
                          if op == "interact" and args["item"] == "bucket"], [source])
        self.assertEqual(state.count("cod_bucket"), 1)

    def test_bucket_tries_next_source_when_interaction_does_not_fill_it(self):
        first, second = (1, 64, 0), (2, 64, 1)
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [2.5, 64.0, 1.5]}
        for changed in (False, True):
            with self.subTest(changed=changed):
                world = OverworldTestWorld(
                    blocks=_flat_floor() | {first: "water", second: "water"},
                    items={"bucket": 1}, entities=[cod],
                )
                world.st.update(is_day=True, time_of_day=6000)
                ex, state = world.session()
                interact = world.interact
                fills = []

                def use(pos, entity_id, item, *, stop_on=None):
                    if item == "bucket":
                        fills.append(tuple(pos))
                        if tuple(pos) == first:
                            return {"changed": changed}
                    return interact(pos, entity_id, item, stop_on=stop_on)

                with patch.object(world, "interact", side_effect=use):
                    drive(CatchAquaticMob(target="fish", radius=20), ex, state)

                self.assertEqual(fills, [first, second])
                self.assertEqual(state.count("cod_bucket"), 1)

    def test_reentering_after_exhausted_bucket_fill_does_not_retry_the_same_source(self):
        world = OverworldTestWorld(blocks=_flat_floor() | {(1, 64, 0): "water"}, items={"bucket": 1})
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()

        with patch.object(world, "interact", return_value={"changed": False}):
            for _ in range(2):
                with self.assertRaisesRegex(EnvBlocked, "装水后未确认获得水桶"):
                    drive(CatchAquaticMob(target="fish", radius=20), ex, state)

        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("bucket"), 1)

    def test_fishing_from_shallow_water_but_not_submerged(self):
        for submerged in (False, True):
            with self.subTest(submerged=submerged):
                cod = {"id": 11, "name": "cod", "type": "animal", "pos": [3.5, 64.0, 0.5]}
                world = OverworldTestWorld(
                    blocks=_flat_floor() | {(x, 64, 0): "water" for x in range(4)},
                    items={"water_bucket": 1, "iron_pickaxe": 1}, entities=[cod],
                )
                world.st.update(is_day=True, time_of_day=6000, on_ground=False,
                                in_water=True, submerged=submerged)
                ex, state = world.session()
                memo_for(state).record_landmark("river", (3, 64, 0))
                self.assertEqual(tactical_fishing_opportunity_reason(state, state.st, memo_for(state)) == "",
                                 not submerged)
                if submerged:
                    with self.assertRaises(Replan):
                        drive(CatchAquaticMob(target="fish", radius=20), ex, state)
                    self.assertEqual(ex.acts, [])
                    self.assertEqual(state.count("water_bucket"), 1)
                else:
                    drive(CatchAquaticMob(target="fish", radius=20), ex, state)
                    self.assertEqual(ex.acts, ["interact"])
                    self.assertEqual(state.count("cod_bucket"), 1)

    def test_held_water_bucket_skips_fish_behind_rock_and_reaches_through_water(self):
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [2.5, 64.0, 0.5]}
        salmon = {"id": 12, "name": "salmon", "type": "animal", "pos": [0.5, 64.0, 4.5]}
        blocks = _flat_floor() | {(1, 64, 0): "stone", (1, 65, 0): "stone",
                                  (0, 64, 3): "water", (0, 64, 4): "water"}
        world = OverworldTestWorld(blocks=blocks, items={"water_bucket": 1}, entities=[cod, salmon])
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()

        drive(CatchAquaticMob(target="fish", radius=20), ex, state)

        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("salmon_bucket"), 1)

    def test_dry_bank_keeps_existing_direct_catch_through_seagrass(self):
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [2.5, 64.0, 0.5]}
        world = OverworldTestWorld(
            blocks=_flat_floor() | {(1, 64, 0): "tall_seagrass", (1, 65, 0): "tall_seagrass"},
            items={"water_bucket": 1}, entities=[cod],
        )
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()

        drive(CatchAquaticMob(target="fish", radius=20), ex, state)

        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("cod_bucket"), 1)

    def test_fishing_moves_to_dry_bank_and_rechecks_same_fish(self):
        for drift in (False, True):
            with self.subTest(drift=drift):
                cod = {"id": 11, "name": "cod", "type": "animal", "pos": [7.5, 64.0, 0.5]}
                blocks = {(x, 63, 0): "stone" for x in range(5)} | {(x, 64, 0): "water" for x in range(5, 10)}
                world = OverworldTestWorld(blocks=blocks, items={"water_bucket": 1}, entities=[cod])
                world.st.update(is_day=True, time_of_day=6000)
                ex, state = world.session()
                move_to = world.move_to

                def move(*args, **kwargs):
                    result = move_to(*args, **kwargs)
                    x, y, z = (int(axis) for axis in result["pos"])
                    self.assertEqual((world.blocks.get((x, y - 1, z)), world.blocks.get((x, y, z))),
                                     ("stone", None))
                    if drift:
                        cod["pos"] = [9.5, 64.0, 0.5]
                    return result

                skill = CatchAquaticMob(target="fish", radius=20)
                with patch.object(world, "move_to", side_effect=move):
                    if drift:
                        with self.assertRaisesRegex(Replan, "鱼已离开"):
                            drive(skill, ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                        self.assertEqual(state.count("water_bucket"), 1)
                    else:
                        drive(skill, ex, state)
                        self.assertEqual(ex.acts, ["move_to", "interact"])
                        self.assertEqual(state.count("cod_bucket"), 1)

    def test_uncooled_nearby_river_opens_fishing_without_a_live_sighting(self):
        for x, day, eligible in ((95, True, True), (97, True, False), (24, False, False)):
            with self.subTest(x=x, day=day):
                world = GridWorld(items={"bucket": 1, "iron_pickaxe": 1})
                world.st.update(is_day=day, time_of_day=6000 if day else 16000)
                _, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("river", (x, 65, 0))
                self.assertEqual(not tactical_fishing_opportunity_reason(state, state.st, memo), eligible)

    def test_empty_river_cools_other_hints_in_its_chunk_but_not_the_next_chunk(self):
        world = OverworldTestWorld(blocks={(x, 63, 0): "stone" for x in range(50)},
                                   items={"bucket": 1, "iron_pickaxe": 1})
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("river", (24, 64, 0))
        memo.record_seen("water", "water", (28, 64, 0))
        now = 100.0
        planner = RulePlanner(clock=lambda: now)
        with patch.object(memo, "_clock", new=lambda: now):
            skill = CatchAquaticMob(target="fish", radius=20)
            with self.assertRaises(EnvBlocked) as ctx:
                drive(skill, ex, state)
            planner.record_environment_block(skill, ctx.exception, state)
            self.assertEqual(ex.acts, ["move_to"])
            self.assertTrue(tactical_fishing_opportunity_reason(state, state.st, memo))
            planner.refresh_environment_blocks(state)
            self.assertIsNotNone(planner.environment_block(skill.goal))
            memo.record_landmark("ocean", (40, 64, 0))
            self.assertEqual(tactical_fishing_opportunity_reason(state, state.st, memo), "")
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(skill.goal))
            memo.remove_landmarks(("ocean",), (40, 64, 0))
            now += 120
            self.assertEqual(tactical_fishing_opportunity_reason(state, state.st, memo), "")

    def test_first_empty_water_stop_can_continue_to_the_next_anchor_while_wading(self):
        first, second = (10, 63, 0), (26, 63, 0)
        world = OverworldTestWorld(blocks={first: "water", second: "water"}, items={"water_bucket": 1})
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("water", "water", first)
        memo.record_landmark("river", second)
        move_to = world.move_to

        def move(*args, **kwargs):
            result = move_to(*args, **kwargs)
            world.st.update(on_ground=False, in_water=True, submerged=False)
            if result["pos"][0] >= second[0]:
                world.entities = [{"id": 11, "name": "salmon", "type": "animal", "pos": [27.5, 63, 0.5]}]
            return result

        with patch.object(world, "move_to", side_effect=move):
            drive(CatchAquaticMob(target="fish", radius=20), ex, state)

        self.assertEqual([params["pos"] for op, params in world.calls if op == "move_to"],
                         [[10.5, 63.0, 0.5], [26.5, 63.0, 0.5]])
        self.assertEqual(state.count("salmon_bucket"), 1)

    def test_underground_water_neither_wakes_nor_routes_surface_fishing(self):
        for kind in ("low_landmark", "low_source", "mine_source", "mine_route"):
            with self.subTest(kind=kind):
                world = OverworldTestWorld(items={"water_bucket": 1})
                world.st.update(is_day=True, time_of_day=6000)
                ex, state = world.session()
                memo = memo_for(state)
                cell = (9, 48 if kind.startswith("low_") else 61, 0)
                if kind == "low_source":
                    memo.record_seen("water", "water", cell)
                else:
                    memo.record_landmark("water", cell)
                    if kind == "mine_source":
                        memo.confirm_water_source(cell, access="mine")
                    elif kind == "mine_route":
                        route = ((6, 64, 0), (7, 63, 0), (8, 62, 0), cell)
                        memo.set_mine_shaft(route[0], lowest_pos=cell, route=route)

                self.assertFalse(t2_overworld.fishing_water_anchor_seen(state, state.st, memo))
                with self.assertRaises(EnvBlocked) as ctx:
                    drive(CatchAquaticMob(target="fish", radius=20), ex, state)
                self.assertEqual((ctx.exception.missing_predicate, ctx.exception.wake_on),
                                 ("fish_at_water", "entity_seen"))
                self.assertEqual(ex.acts, [])

    def test_fish_found_after_landmark_travel_allows_bucket_crafting(self):
        water = (26, 64, 0)
        world = OverworldTestWorld(
            blocks={**{(x, 63, z): "stone" for x in range(29) for z in range(-1, 3)},
                    water: "water", (24, 64, 1): "crafting_table"},
            items={"iron_ingot": 6, "iron_pickaxe": 1, "crafting_table": 1},
        )
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("river", (24, 64, 0))
        get_entities = world.get_entities
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [26.5, 64.0, 0.5], "health": 3}

        def observe(**kwargs):
            if not world.entities and world.st["pos"][0] >= 23 and not world.items.get("cod_bucket"):
                world.entities.append(cod)
            return get_entities(**kwargs)

        self.assertEqual(tactical_fishing_opportunity_reason(state, state.st, memo), "")
        with patch.object(world, "get_entities", side_effect=observe):
            drive(CatchAquaticMob(target="fish", radius=20), ex, state)
        self.assertEqual(ex.acts, ["move_to", "craft", "interact", "interact"])
        self.assertEqual(state.count("cod_bucket"), 1)
        self.assertEqual(state.count("iron_ingot"), 3)


class WaxFurnaceWorld(CopperFurnaceWorld):
    def find_blocks(self, types=None, radius=16, limit=20, *, properties=None, mature=None):
        return super().find_blocks(types, radius, limit)

    def wax_clock(self):
        def advance(seconds):
            self.now += seconds

        return patch("mcagent.skills.t2_overworld.time", SimpleNamespace(sleep=advance))


class WaxCopperSmeltingTests(unittest.TestCase):
    def test_narrow_recess_smelt_reopens_once_and_reclaims_the_portable_furnace(self):
        blocks = {(x, y, z): "stone" for x in range(-1, 2) for y in range(63, 67)
                  for z in range(-1, 2) if (x, y, z) not in {(0, 64, 0), (0, 65, 0)}}
        world = WaxFurnaceWorld({"raw_copper": 3, "coal": 1, "furnace": 1, "stone_pickaxe": 1},
                                blocks=blocks, smelt_after=30)
        ex, state = world.session()
        original_view = world.window_view
        missed = []

        def window_view(target, **kwargs):
            if world.input_at is not None and world.now > world.input_at and not missed:
                missed.append(tuple(target["pos"]))
                raise ApiError("no_window")
            return original_view(target, **kwargs)

        with world.wax_clock(), patch.object(world, "window_view", side_effect=window_view):
            drive(_smelt_copper_ingots(ex, state, 3, 16), ex)

        placed, = [tuple(args["pos"]) for op, args in world.calls if op == "place"]
        self.assertEqual(missed, [placed])
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [placed, placed])
        self.assertEqual(set(blocks) - set(world.blocks), {placed})
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertEqual(state.count("furnace"), 1)
        self.assertNotIn(placed, memo_for(state).stations("furnace"))
        self.assertEqual(world.ops, [("put", "raw_copper", placed), ("put", "coal", placed),
                                     ("take", "copper_ingot", placed)])

    def test_existing_furnace_poll_reopens_at_most_once_and_only_if_still_present(self):
        for disappears in (False, True):
            with self.subTest(disappears=disappears):
                world = WaxFurnaceWorld({"raw_copper": 1, "coal": 1}, smelt_after=10)
                ex, state = world.session()
                original_view = world.window_view
                failed_views = []

                def window_view(target, **kwargs):
                    if world.input_at is not None and world.now > world.input_at:
                        failed_views.append(tuple(target["pos"]))
                        if disappears:
                            del world.blocks[FURNACE]
                        raise ApiError("no_window")
                    return original_view(target, **kwargs)

                with world.wax_clock(), patch.object(world, "window_view", side_effect=window_view):
                    with self.assertRaisesRegex(Replan, "no_window"):
                        drive(_smelt_copper_ingots(ex, state, 1, 16), ex)

                self.assertEqual(failed_views, [FURNACE] * (1 if disappears else 2))
                self.assertEqual(world.ops, [("put", "raw_copper", FURNACE), ("put", "coal", FURNACE)])
                self.assertFalse(any(op in ("place", "dig") for op, _ in world.calls))


class NestCampfireWorld(GridWorld):
    campfire_lit = True

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "campfire":
            block["properties"] = {"lit": self.campfire_lit}
        return block


class NestCampfirePlatformTests(unittest.TestCase):
    nest = (0, 75, 0)
    fire = (0, 70, 0)
    pad = (0, 69, 0)
    leaf = (0, 73, 0)

    def setUp(self):
        protection = patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])
        protection.start()
        self.addCleanup(protection.stop)

    def test_suspended_nest_uses_only_the_blocks_needed_to_reach_its_column(self):
        for anchor_x, items, pads in (
            (1, {"cobblestone": 1}, [("cobblestone", self.pad)]),
            (2, {"cobblestone": 1, "oak_planks": 1},
             [("cobblestone", (1, 69, 0)), ("oak_planks", self.pad)]),
        ):
            with self.subTest(anchor_x=anchor_x):
                anchor = (anchor_x, 69, 0)
                # The one-block case starts across the fire cell's edge even
                # though the player's feet are in the neighboring block.
                start_x = 1.15 if anchor_x == 1 else 2.5
                world = NestCampfireWorld(
                    pos=(start_x, 70.0, 0.5),
                    blocks={self.nest: "bee_nest", self.leaf: "oak_leaves", anchor: "stone"},
                    items={"campfire": 1, **items},
                )
                ex, state = world.session()

                with patch("mcagent.skills.t2_overworld.card_hit") as hit:
                    drive(_ensure_campfire_under_nest(ex, state, self.nest), ex)

                self.assertEqual(
                    [(args["item"], tuple(args["pos"])) for op, args in world.calls if op == "place"],
                    [*pads, ("campfire", self.fire)],
                )
                if anchor_x == 1:
                    self.assertIn("move_to", ex.acts)
                self.assertEqual(world.get_block(self.fire), {"name": "campfire", "properties": {"lit": True}})
                self.assertEqual(world.blocks[anchor], "stone")
                self.assertTrue(all((0, y, 0) not in world.blocks for y in range(71, 75)))
                self.assertTrue(all(world.items[item] == 0 for item in items))
                self.assertIn("C-1184", [call.args[0] for call in hit.call_args_list])

    def test_unsafe_or_unaffordable_platform_still_cools_without_editing(self):
        for anchor_x, anchor, items, protected in (
            (3, "stone", {"cobblestone": 2}, False),  # Outside the two-block budget.
            (1, "stone_slab", {"cobblestone": 2}, False),
            (1, "lava", {"cobblestone": 2}, False),
            (2, "stone", {"cobblestone": 1}, False),
            (1, "stone", {"cobblestone": 2}, True),
        ):
            with self.subTest(anchor_x=anchor_x, anchor=anchor, items=items, protected=protected):
                world = NestCampfireWorld(
                    pos=(3.5, 70.0, 0.5),
                    blocks={self.nest: "bee_nest", (3, 69, 0): "stone", (anchor_x, 69, 0): anchor},
                    items={"campfire": 1, **items},
                )
                ex, state = world.session()

                with patch("mcagent.skills.t2_overworld.is_protected_cell",
                           side_effect=lambda pos: protected and pos == self.pad):
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(_ensure_campfire_under_nest(ex, state, self.nest), ex)

                self.assertEqual(blocked.exception.wake_on, "cooldown")
                self.assertTrue(memo_for(state).is_region_blocked("nest_campfire:overworld", self.nest))
                self.assertFalse(any(op in ("place", "dig") for op, _ in world.calls))

    def test_rechecks_support_and_smoke_before_placing_fire(self):
        for support_lost in (True, False):
            with self.subTest(support_lost=support_lost):
                world = NestCampfireWorld(
                    pos=(1.5, 70.0, 0.5),
                    blocks={self.nest: "bee_nest", (1, 69, 0): "stone"},
                    items={"campfire": 1, "cobblestone": 1},
                )
                ex, state = world.session()

                def change_after_pad_placement():
                    for step in _ensure_campfire_under_nest(ex, state, self.nest):
                        yield step
                        if step.get("op") == "place" and tuple(step["pos"]) == self.pad:
                            if support_lost:
                                del world.blocks[self.pad]
                                world.invalidate_block_cache(self.pad)
                            else:
                                world.blocks[self.leaf] = "stone"
                                world.invalidate_block_cache(self.leaf)

                with self.assertRaises(EnvBlocked):
                    drive(change_after_pad_placement(), ex)

                self.assertEqual([args["item"] for op, args in world.calls if op == "place"], ["cobblestone"])
                self.assertEqual(world.items["campfire"], 1)

    def test_unlit_fire_does_not_complete_platform(self):
        world = NestCampfireWorld(
            pos=(1.5, 70.0, 0.5),
            blocks={self.nest: "bee_nest", (1, 69, 0): "stone"},
            items={"campfire": 1, "cobblestone": 1},
        )
        world.campfire_lit = False
        ex, state = world.session()

        with patch("mcagent.skills.t2_overworld.card_hit") as hit:
            with self.assertRaisesRegex(EnvBlocked, "未确认营火点燃"):
                drive(_ensure_campfire_under_nest(ex, state, self.nest), ex)

        self.assertEqual(world.blocks[self.fire], "campfire")
        self.assertNotIn("C-1184", [call.args[0] for call in hit.call_args_list])
