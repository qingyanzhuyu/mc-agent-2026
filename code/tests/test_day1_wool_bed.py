"""Offline Day-1 wool and dusk bed regressions."""
import math
import time
import unittest
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.bed_dispatch import choose_bed_priority, choose_sleep_priority
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import day_bed_prep_ready
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import make
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.survival_camp import (
    SleepInBed, _bed_placement, _dye_mixed_wool_for_bed, _shear_for_wool, known_bed_for_sleep, needs_wool_for_bed,
    shelter_sleep_ready,
)
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.wool_surface import nearest_wool_landmark
from mcagent.skills.world_memo import memo_for
from test_sprint1_survival_food import FoodWorld, _animal, _hostile
from test_survival import SLEEP, progress
from test_t1_recipes import FullCraftWorld
from test_terrain_view import _Gateway


def sheep(eid, x, **extra):
    return _animal("sheep", eid, (x, 64, 0.5), **extra)


def sight(world, state, *, age=0):
    rows = world.get_entities(radius=48, types=["sheep"])["entities"]
    state.record_entity_observation(state.world_scope(), time.monotonic() - age, state.pos, 48, ("sheep",), rows)


def dispatch_wool(skill):
    return skill is not None and skill.name == "gather_food" and skill.args.get("for_wool") is True


class WoolWorld(FoodWorld):
    def __init__(self, *, items=None, blocks=None, **kwargs):
        floor = {(x, 63, z): "stone" for x in range(13, 26) for z in range(-2, 3)}
        floor.update(blocks or {})
        super().__init__(items={"stone_sword": 1, "stone_pickaxe": 1, **(items or {})}, blocks=floor, **kwargs)
        self.slept = False

    @property
    def attacked(self):
        return [args["entity_id"] for op, args in self.calls if op == "attack"]

    def craft(self, item, count=1, **kwargs):
        if item == "white_wool" and self.items.get("string", 0) >= 4 * count:
            self.calls.append(("craft", {"item": item, "count": count}))
            self.items["string"] -= 4 * count
            self.items[item] = self.items.get(item, 0) + count
            return {"crafted": item, "gained": count}
        if item != "white_bed":
            return super().craft(item, count, **kwargs)
        assert "crafting_table" in self.blocks.values()
        self.calls.append(("craft", {"item": item, "count": count}))
        for material in ("oak_planks", "white_wool"):
            assert self.items.get(material, 0) >= 3 * count
            self.items[material] -= 3 * count
        self.items[item] = count
        return {"crafted": item, "gained": count}

    def place(self, item, pos=None, **kwargs):
        result = super().place(item, pos=pos, **kwargs)
        if item == "white_bed":
            x, y, z = pos
            self.blocks[x + 1, y, z] = item
        return result

    def interact(self, pos=None, entity_id=None, item=None, **kwargs):
        assert self.blocks[tuple(pos)] == "white_bed"
        assert self.st["time_of_day"] >= 12542 or self.st.get("thundering") is True
        self.st["is_sleeping"] = self.slept = True
        return {"slept": True}

    def advancements(self, status="completed", include_recipes=False):
        result = super().advancements(status=status, include_recipes=include_recipes)
        if self.slept:
            result["advancements"].extend(progress(SLEEP)["advancements"])
        return result


class SealedBedWorld(WoolWorld):
    foot, head = (1, 64, 0), (2, 64, 0)
    exit = (-1, 64, 0)
    cap = (0, 66, 0)

    def __init__(self, *, items, distance=8.6, backing="stone"):
        self.walls = {(x, y, z): "dirt" for x, z in ((-1, 0), (1, 0), (0, -1), (0, 1), (2, 0))
                      for y in (64, 65)}
        self.cover = {(x, y, z): "stone" for x, z in ((1, -1), (1, 1), (2, -1), (2, 1), (3, 0))
                      for y in (64, 65)}
        self.cover.update({self.cap: "stone", (1, 66, 0): "stone", (2, 66, 0): "stone"})
        super().__init__(items={"stone_pickaxe": 0, **items},
                         blocks={**self.walls, **self.cover, (3, 64, 0): backing},
                         time_of_day=14000, is_day=False,
                         nearest_hostile={"id": 99, "name": "creeper", "dist": distance})

    def session(self):
        ex, state = super().session()
        state.set_sealed_shelter({
            "kind": "surface_box", "pos": (0, 64, 0), "dim": "overworld",
            "cap": self.cap, "exit_cells": (self.exit,), "entrance": (0, 64, 0),
            "exit_plan": {"mode": "surface_box", "placed": self.walls.copy()},
        })
        return ex, state

    def place(self, item, pos=None, **kwargs):
        if item == "white_bed":
            assert tuple(pos) == self.foot
            assert self.foot not in self.blocks and self.head not in self.blocks
        return super().place(item, pos=pos, **kwargs)

    def dig(self, pos, collect=True, **kwargs):
        assert not collect, "自动拾取可能寻路离开原站位"
        return super().dig(pos, collect=collect, **kwargs)


class ShearDropWorld(WoolWorld):
    def interact(self, pos=None, entity_id=None, item=None, **kwargs):
        if item != "shears":
            return super().interact(pos, entity_id, item, **kwargs)
        self.calls.append(("interact", {"entity_id": entity_id, "item": item}))
        self._need(item)
        animal = next(e for e in self.entities if e["id"] == entity_id)
        if animal.get("sheared") or animal.get("is_baby"):
            raise ApiError("cannot_interact", "sheep cannot be sheared")
        animal["sheared"] = True
        self._next_drop_id += 1
        self.entities.append({"id": self._next_drop_id, "type": "item", "name": "item",
                              "item": "white_woolx2", "pos": list(animal["pos"])})
        # §4.4 gained describes inventory, not wool still on the ground.
        return {"entity": {"id": entity_id, "name": "sheep"}, "gained": {}}


class BedShearsWorld(ShearDropWorld):
    def craft(self, item, count=1, **kwargs):
        if item != "shears":
            return super().craft(item, count, **kwargs)
        assert self.items.get("iron_ingot", 0) >= 2 * count
        self.calls.append(("craft", {"item": item, "count": count}))
        self.items["iron_ingot"] -= 2 * count
        self.items["shears"] = count
        return {"crafted": item, "gained": count, "used_table": False}


class TimeoutWorld(WoolWorld):
    def __init__(self, *, productive, hurt=False, **kwargs):
        super().__init__(**kwargs)
        self.productive = productive
        self.hurt = hurt
        self.approaches = []

    def move_to(self, *args, pos=None, timeout=None, **kwargs):
        self.approaches.append((pos[0], timeout))
        if pos[0] == 15.5:
            if self.productive:
                self.st["pos"] = [10.5, 64, 0.5]
                self.entities[0]["pos"][0] = 16.5
            if self.hurt:
                self.st["health"] -= 1
            raise ApiError("timeout", "approach timed out")
        return super().move_to(*args, pos=pos, timeout=timeout, **kwargs)


class EdgeWoolWorld(WoolWorld):
    def move_wool_to_edge(self):
        drop = next(e for e in self.entities if e.get("item") == "white_woolx1")
        drop["pos"] = [3.8, 64, 0.5]

    def attack(self, entity_id, timeout_ms=20000, **kwargs):
        receipt = super().attack(entity_id, timeout_ms, **kwargs)
        self.move_wool_to_edge()
        return receipt

    def interact(self, pos=None, entity_id=None, item=None, **kwargs):
        if entity_id is None:
            return super().interact(pos=pos, item=item, **kwargs)
        self.calls.append(("interact", {"entity_id": entity_id, "item": item}))
        if entity_id == 1:
            raise ApiError("cannot_interact", "shearing rejected")
        animal = next(e for e in self.entities if e["id"] == entity_id)
        animal["sheared"] = True
        self.entities.append({"id": 9001, "type": "item", "name": "item",
                              "item": "white_woolx1", "pos": list(animal["pos"])})
        self.move_wool_to_edge()
        return {"gained": {"white_wool": 1}}


class Day1WoolBedTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("mcagent.skills.base._COOLDOWN", clear=True))

    def test_string_without_sheep_only_dispatches_verified_wool_batches(self):
        for string, batches, focused in ((4, 1, True), (8, 2, False), (14, 3, True)):
            with self.subTest(string=string, focused=focused):
                table = (0, 64, -2)
                world = WoolWorld(items={"string": string, "oak_planks": 3},
                                  blocks={table: "crafting_table"} if batches == 3 else {},
                                  time_of_day=8000, armor_points=4)
                ex, state = world.session()
                sight(world, state)
                if batches == 3:
                    memo_for(state).record_station("crafting_table", table)
                rules = RulePlanner(target_goal="sleep_in_bed" if focused else None, min_verified="live")
                if focused:
                    decision = rules.choose_for_objective(state)
                else:
                    decision = choose_bed_priority(rules, state, state.snapshot(), collect_food_first=False,
                                                   first_iron=True)
                self.assertTrue(dispatch_wool(decision.skill))
                self.assertEqual(decision.skill.args["bed_source"], "string")
                drive(decision.skill, ex, state)
                self.assertEqual(ex.acts, ["craft"] * batches)
                self.assertEqual(state.count("string"), string - 4 * batches)
                self.assertEqual(state.count("white_wool"), batches)
                self.assertEqual(needs_wool_for_bed(state), batches < 3)
                self.assertEqual(decision.skill.verify_done(state), "")
                self.assertFalse(day_bed_prep_ready(state, state.snapshot(), ()))

                world.st.update(is_day=False, time_of_day=15000)
                state.set_status(world.status())
                sleep = choose_sleep_priority(rules, state, state.snapshot(), first_iron=True)
                if batches < 3:
                    self.assertIsNone(sleep)
                    self.assertIsNone(rules.choose_for_objective(state).skill if focused else
                                      choose_bed_priority(rules, state, state.snapshot(), collect_food_first=False))
                    self.assertFalse(world.slept)
                else:
                    drive(sleep.skill, ex, state)
                    self.assertTrue(world.slept)
                    self.assertEqual([args["item"] for op, args in world.calls if op == "craft"],
                                     ["white_wool"] * 3 + ["white_bed"])

    def test_string_wool_can_enable_a_verified_dye_recipe_without_counting_as_three(self):
        class DyeWorld(WoolWorld):
            def craft(self, item, count=1, **kwargs):
                if item == "white_wool" and self.items["string"] == 0:
                    for material in ("black_wool", "white_dye"):
                        assert self.items[material] >= count
                        self.items[material] -= count
                    self.items[item] += count
                    self.calls.append(("craft", {"item": item}))
                    return {"crafted": item, "gained": count}
                return super().craft(item, count, **kwargs)

        table = (-2, 64, 0)
        world = DyeWorld(items={"black_wool": 2, "white_dye": 2, "string": 4, "oak_planks": 3},
                         blocks={table: "crafting_table"}, time_of_day=8000, armor_points=4)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table)
        rules = RulePlanner(target_goal="sleep_in_bed")
        self.assertTrue(needs_wool_for_bed(state))
        prep = rules.choose_for_objective(state).skill
        self.assertEqual(prep.args["bed_source"], "string")
        drive(prep, ex, state)
        self.assertEqual(state.count("white_wool"), 1)
        self.assertEqual(state.count("black_wool"), 2)
        self.assertFalse(needs_wool_for_bed(state))  # Confirmed stock can now be dyed.
        self.assertFalse(world.slept)

        world.st.update(is_day=False, time_of_day=15000)
        state.set_status(world.status())
        sleep = choose_sleep_priority(rules, state, state.snapshot(), first_iron=True).skill
        sleep.ready_materials_only = True
        drive(sleep, ex, state)
        self.assertTrue(world.slept)
        self.assertEqual([args["item"] for op, args in world.calls if op == "craft"],
                         ["white_wool"] * 3 + ["white_bed"])
        self.assertEqual(state.count("black_wool"), 0)

    def test_string_wool_does_not_replay_acknowledgment_without_inventory_gain(self):
        world = WoolWorld(items={"string": 4, "stone_sword": 0})
        ex, state = world.session()
        rules = RulePlanner(target_goal="sleep_in_bed")
        prep = rules.choose_for_objective(state).skill
        self.assertEqual(prep.args["bed_source"], "string")
        with patch.object(world, "craft", return_value={"crafted": "white_wool", "gained": 1}):
            with self.assertRaises(Replan):
                drive(prep, ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("string"), 4)
        self.assertEqual(state.count("white_wool"), 0)

    def test_sealed_night_dispatches_string_wool_in_place(self):
        world = SealedBedWorld(items={"string": 4}, distance=30)
        ex, state = world.session()
        rules = RulePlanner(read_block=world.get_block, target_goal="sleep_in_bed")
        shelter = state.get_sealed_shelter()
        self.assertEqual(rules._shelter_work_ready(state, shelter, time.monotonic()), "gather_food")
        decision = rules._choose_shelter_work(state, state.snapshot(), shelter)
        self.assertEqual(decision.skill.args["bed_source"], "string")
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("white_wool"), 1)
        self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot(), sealed_stance=True))

    def test_focused_daylight_can_collect_a_remembered_or_newly_discovered_village_bed(self):
        foot, head, bell = (8, 64, 0), (9, 64, 0), (7, 64, 2)

        class BedVillageWorld(WoolWorld):
            def find_blocks(self, types=None, radius=16, limit=20, **_):
                rows = [{"pos": pos, "name": name} for pos, name in self.blocks.items()
                        if name in types and math.dist(pos, self.st["pos"]) <= radius]
                return {"blocks": rows[:limit]}

            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) in (foot, head):
                    self.blocks.pop(head if tuple(pos) == foot else foot, None)
                return result

        for scenario in ("unremembered", "remembered", "bound"):
            with self.subTest(scenario=scenario):
                world = BedVillageWorld(blocks={foot: "white_bed", head: "white_bed", bell: "bell"})
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("village", bell, meta={"block": "bell"})
                if scenario == "remembered":
                    memo.record_station("white_bed", foot, scope="field")
                    memo.record_seen("station", "white_bed", foot, tag="village_bed", status="reachable")
                else:
                    self.assertEqual(memo.stations("bed"), [])
                if scenario == "bound":
                    memo.set_respawn_bed((110, 64, 0), (109, 64, 0), "white_bed")
                before = memo.get_respawn_bed()
                rules = RulePlanner(target_goal="sleep_in_bed", min_verified="live")
                prep = rules.choose_for_objective(state).skill
                if scenario == "bound":
                    self.assertIsNone(prep)
                    self.assertEqual(ex.acts, [])
                else:
                    self.assertTrue(dispatch_wool(prep))
                    self.assertEqual(prep.args["bed_source"], "village")
                    drive(prep, ex, state)
                    self.assertEqual(ex.acts, ["move_to", "dig"])
                    self.assertEqual(state.count("white_bed"), 1)
                    self.assertEqual(memo.stations("bed"), [])
                    self.assertFalse(world.slept)
                self.assertEqual(memo.get_respawn_bed(), before)

    def test_known_village_bed_is_used_directly_at_night_without_wool(self):
        foot, head = (8, 64, 0), (9, 64, 0)
        world = WoolWorld(blocks={foot: "white_bed", head: "white_bed"}, time_of_day=15000, is_day=False)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station("white_bed", foot, scope="field")
        memo.record_seen("station", "white_bed", foot, tag="village_bed", status="reachable")
        rules = RulePlanner(target_goal="sleep_in_bed", min_verified="live")
        decision = choose_sleep_priority(rules, state, state.snapshot(), first_iron=True)
        self.assertEqual(decision.skill.name, "sleep_in_bed")
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["move_to", "interact"])
        self.assertTrue(world.slept)

    def test_daylight_flock_beyond_64_uses_bounded_legs_and_rescans(self):
        flock = (76, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(80) for z in range(-4, 5)}
        for live in (True, False):
            with self.subTest(live=live):
                world = WoolWorld(blocks=floor, time_of_day=800,
                                  entities=[sheep(eid, x) for eid, x in ((5, 74.5), (6, 76.5), (7, 77.5))]
                                  if live else [])
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("sheep_flock", flock)
                self.assertFalse(world.attacked)
                rules = RulePlanner(target_goal="sleep_in_bed", min_verified="live")
                skill = choose_bed_priority(rules, state, state.snapshot(), collect_food_first=False,
                                            first_iron=True).skill
                self.assertTrue(dispatch_wool(skill), skill)
                if live:
                    drive(skill, ex, state)
                    self.assertCountEqual(world.attacked, [5, 6, 7])
                    self.assertEqual(state.count("white_wool"), 3)
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertFalse(world.attacked)
                    self.assertFalse(memo.has_landmark("sheep_flock"))
                    self.assertFalse(day_bed_prep_ready(state, state.snapshot(), ()))
                    self.assertFalse(make("gather_food", {"for_wool": True}).can_start(state))
                here = (0.5, 64, 0.5)
                moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
                self.assertGreaterEqual(len(moves), 3)
                for stance in moves:
                    self.assertLessEqual(math.dist(here, stance), 28)
                    here = stance
                last_landmark_move = next(i for i, (op, args) in enumerate(world.calls)
                                          if op == "move_to" and args["pos"][0] >= 64)
                self.assertTrue(any(op == "get_entities" and "sheep" in (args["types"] or ())
                                    for op, args in world.calls[last_landmark_move + 1:]))

    def test_far_flock_stops_after_daylight_ends_without_consuming_the_pin(self):
        flock = (76, 64, 0)
        floor = {(x, 63, z): "stone" for x in range(80) for z in range(-4, 5)}
        world = WoolWorld(blocks=floor, time_of_day=800, entities=[sheep(7, 76.5)])
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep_flock", flock)
        move = world.move_to

        def night_after_leg(*args, **kwargs):
            receipt = move(*args, **kwargs)
            world.st.update(is_day=False, time_of_day=15000)
            return receipt

        with patch.object(world, "move_to", side_effect=night_after_leg):
            with self.assertRaises(Replan):
                drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertFalse(world.attacked)
        self.assertEqual(memo.landmarks("sheep_flock"), [flock])

    def test_afternoon_empty_flock_rescan_cools_all_landmarks_in_scan(self):
        flock = (35, 64, 0)
        world = WoolWorld(items={"stone_pickaxe": 0, "oak_planks": 3, "crafting_table": 1},
                          time_of_day=9000, blocks={(35, 63, 0): "grass_block"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep", flock)
        memo.record_landmark("sheep_flock", flock)
        memo.record_landmark("sheep", (47, 64, 0))
        memo.record_landmark("sheep_flock", (71, 64, 0))  # exactly 36 blocks from the rescan
        memo.record_landmark("sheep_flock", (26, 64, 0))
        memo.mark_unreachable((26, 64, 0))
        memo.record_landmark("sheep", (132, 64, 0))
        memo.record_landmark("sheep", (27, 64, 0), dimension="the_nether")
        sight(world, state)
        self.assertTrue(day_bed_prep_ready(state, state.snapshot(), ()))
        rules = RulePlanner(target_goal="sleep_in_bed")
        skill = rules.choose_for_objective(state).skill
        self.assertTrue(dispatch_wool(skill), skill)
        before = len(world.calls)
        with patch.object(voxel_cache_for(state), "_clock", return_value=100.0) as clock:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
            self.assertEqual(blocked.exception.wake_on, "cooldown")
            self.assertFalse(day_bed_prep_ready(state, state.snapshot(), ()))
            self.assertFalse(make("gather_food", {"for_wool": True}).can_start(state))
            self.assertIsNone(nearest_wool_landmark(state, state.pos))
            self.assertEqual(memo.landmarks("sheep"), [(132, 64, 0)])
            self.assertEqual(memo.landmarks("sheep_flock"), [])
            self.assertEqual(memo.landmarks("sheep", dimension="the_nether"), [(27, 64, 0)])
            clock.return_value = 280.0
            self.assertFalse(day_bed_prep_ready(state, state.snapshot(), ()))
            self.assertEqual(nearest_wool_landmark(state, (36.5, 64, 0.5)), (132, 64, 0))
            clock.return_value = 699.0
            memo.record_landmark("sheep", flock)  # The same cell can be observed again after cleanup.
            self.assertIsNone(nearest_wool_landmark(state, state.pos))
            clock.return_value = 700.0
            self.assertEqual(nearest_wool_landmark(state, state.pos), flock)
        calls = world.calls[before:]
        self.assertEqual([tuple(args["pos"]) for op, args in calls if op == "move_to"], [(35.5, 64, 0.5)])
        after_move = next(i for i, (op, _) in enumerate(calls) if op == "move_to")
        self.assertTrue(any(op == "get_entities" and args["radius"] == 36
                            for op, args in calls[after_move + 1:]))
        self.assertFalse(world.attacked)

    def test_flock_rescan_accepts_dry_landing_2_15_blocks_from_target(self):
        flock = (35, 64, 0)
        world = WoolWorld(pos=(13.5, 64, 0.5), time_of_day=9000,
                          blocks={(33, 63, 0): "stone", (35, 63, 0): "stone"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep_flock", flock)

        def stop_within_tolerance(*_, pos, rng, **__):
            self.assertEqual((pos, rng), ((35.5, 64, 0.5), 2))
            world.st["pos"] = [33.35, 64.0, 0.5]
            return {"pos": list(world.st["pos"]), "dist": 2.15}

        with (patch.object(voxel_cache_for(state), "_clock", return_value=100.0) as clock,
              patch.object(world, "move_to", side_effect=stop_within_tolerance)):
            with self.assertRaises(EnvBlocked):
                drive(make("gather_food", {"for_wool": True}), ex, state)
            clock.return_value = 150.0
            self.assertFalse(memo.has_landmark("sheep_flock"))
            self.assertFalse(make("gather_food", {"for_wool": True}).can_start(state))

    def test_failed_or_short_flock_leg_does_not_trigger_a_rescan(self):
        for outcome in ("path_not_found", "read_timeout", "stopped_short"):
            with self.subTest(outcome=outcome):
                world = WoolWorld(pos=(13.5, 64, 0.5), time_of_day=9000, blocks={(35, 63, 0): "stone"})
                ex, state = world.session()
                memo = memo_for(state)
                flock = (35, 64, 0)
                memo.record_landmark("sheep", flock)

                def move(*_, **__):
                    if outcome != "stopped_short":
                        raise ApiError(outcome, "flock approach failed")
                    world.st["pos"] = [32.9, 64.0, 0.5]
                    return {"pos": list(world.st["pos"]), "dist": 2.6}

                with (patch.object(voxel_cache_for(state), "_clock", return_value=100.0) as clock,
                      patch.object(world, "move_to", side_effect=move) as attempt):
                    with self.assertRaises(EnvBlocked):
                        drive(make("gather_food", {"for_wool": True}), ex, state)
                    attempt.assert_called_once()
                    scans = [args["radius"] for op, args in world.calls
                             if op == "get_entities" and "sheep" in (args["types"] or ())]
                    self.assertEqual(scans, [36])
                    self.assertIsNone(nearest_wool_landmark(state, state.pos))
                    clock.return_value = 150.0
                    self.assertEqual(nearest_wool_landmark(state, state.pos), flock)

    def test_flock_cools_only_the_target_if_unreached_or_rescan_sees_sheep(self):
        flock, neighbor = (35, 64, 0), (47, 64, 0)
        for obstacle in ("unreached", "sheep_outside_hunt_radius"):
            with self.subTest(obstacle=obstacle):
                world = WoolWorld(pos=(13.5, 64, 0.5), time_of_day=9000,
                                  blocks={(35, 63, 0): "stone", (47, 63, 0): "stone"},
                                  entities=[sheep(1, 64.5)] if obstacle == "sheep_outside_hunt_radius" else [])
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("sheep", flock)
                memo.record_landmark("sheep_flock", neighbor)
                move_error = ApiError("path_not_found", "flock unreachable") if obstacle == "unreached" else None
                with (patch.object(voxel_cache_for(state), "_clock", return_value=100.0) as clock,
                      patch.object(world, "move_to", wraps=world.move_to, side_effect=move_error)):
                    with self.assertRaises(EnvBlocked):
                        drive(make("gather_food", {"for_wool": True}), ex, state)
                    self.assertEqual(nearest_wool_landmark(state, state.pos), neighbor)
                    clock.return_value = 150.0
                    self.assertEqual(nearest_wool_landmark(state, state.pos), flock)

    def test_unsafe_flock_stance_cools_then_hunt_prefers_a_flatter_backup(self):
        first, steep, flat = (20, 64, 0), (25, 84, 0), (46, 64, 0)
        for obstacle in ({(20, 65, 0): "stone"}, {(20, 63, 0): "water"}):
            with self.subTest(obstacle=obstacle):
                world = WoolWorld(items={"white_wool": 2}, time_of_day=9000, entities=[sheep(7, 46.5)],
                                  blocks={**obstacle, (25, 83, 0): "stone", (46, 63, 0): "grass_block"})
                ex, state = world.session()
                origin = state.pos
                memo = memo_for(state)
                memo.record_landmark("sheep", first)
                memo.record_landmark("sheep", steep)
                memo.record_landmark("sheep_flock", flat)

                with patch.object(voxel_cache_for(state), "_clock", return_value=100.0) as clock:
                    drive(make("gather_food", {"for_wool": True}), ex, state)
                    self.assertEqual(nearest_wool_landmark(state, origin), steep)
                    clock.return_value = 150.0
                    self.assertEqual(nearest_wool_landmark(state, origin), first)

                moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
                self.assertEqual(moves[0], (46.5, 64, 0.5))
                self.assertEqual(world.attacked, [7])
                self.assertEqual(state.count("white_wool"), 3)

    def test_unsafe_flock_search_stops_after_four_distinct_candidates(self):
        blocked = [(x, 64, 0) for x in (5, 15, 25, 35)]  # Space beyond the memo's 8-block merge radius.
        available = (46, 64, 0)
        world = WoolWorld(time_of_day=9000, entities=[sheep(7, 46.5)],
                          blocks={(x, y + 1, z): "stone" for x, y, z in blocked}
                          | {(46, 63, 0): "grass_block"})
        ex, state = world.session()
        memo = memo_for(state)
        for cell in blocked:
            memo.record_landmark("sheep", cell)
        memo.record_landmark("sheep_flock", blocked[0])
        memo.record_landmark("sheep_flock", available)

        with self.assertRaises(EnvBlocked):
            drive(make("gather_food", {"for_wool": True}), ex, state)

        self.assertFalse(any(op == "move_to" for op, _ in world.calls))
        self.assertEqual(nearest_wool_landmark(state, state.pos), available)

    def test_bed_crafts_shears_before_travelling_even_without_weapon_or_table(self):
        for focused in (False, True):
            with self.subTest(focused=focused):
                world = BedShearsWorld(
                    items={"stone_sword": 0, "iron_pickaxe": 1, "iron_ingot": 3, "cooked_beef": 8},
                    entities=[sheep(i, x) for i, x in enumerate((35.5, 36.5, 37.5), 1)],
                    blocks={(x, 63, 0): "grass_block" for x in range(34, 40)},
                )
                ex, state = world.session()
                memo_for(state).record_landmark("sheep_flock", (35, 64, 0))
                rules = RulePlanner(target_goal="sleep_in_bed" if focused else None, gate_first_iron=True)
                choose = rules.choose_for_objective if focused else rules.choose
                first = choose(state).skill
                self.assertEqual((first.name, first.args["item"]), ("craft_iron_gear", "shears"))
                drive(first, ex, state)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(state.count("iron_ingot"), 1)
                wool = choose(state).skill
                self.assertTrue(dispatch_wool(wool), wool)
                drive(wool, ex, state)
                self.assertEqual([r["entity_id"] for op, r in world.calls if op == "interact"], [1, 2])
                self.assertGreaterEqual(state.count("white_wool"), 3)
                self.assertFalse(world.attacked)

    def test_first_pick_keeps_its_ingots_and_funded_shears_precede_armor(self):
        for pick, ingots, expected in ((0, 3, "iron_pickaxe"), (1, 5, "shears")):
            with self.subTest(pick=pick):
                world = WoolWorld(
                    items={"iron_pickaxe": pick, "iron_ingot": ingots, "stick": 2, "crafting_table": 1,
                           "oak_planks": 8, "cooked_beef": 8},
                    entities=[sheep(1, 2.5)],
                )
                _, state = world.session()
                sight(world, state)
                rules = RulePlanner(gate_first_iron=True)
                rules.completed_advancements.add("minecraft:story/smelt_iron")
                decision = rules.choose(state)
                self.assertEqual((decision.skill.name, decision.skill.args.get("item")),
                                 ("craft_iron_gear", expected), decision.reason)

    def test_due_iron_furnace_is_collected_before_crafting_bed_shears(self):
        pos = (2, 64, 0)
        world = BedShearsWorld(items={"iron_pickaxe": 1, "cooked_beef": 8},
                               entities=[sheep(1, 4.5)], blocks={pos: "furnace"})
        world.furnace["output"] = [{"name": "iron_ingot", "count": 2, "slot": 2}]
        ex, state = world.session()
        sight(world, state)
        lease_book_for(state).register_lease(pos, input_item="raw_iron", count=2, ready_at=time.monotonic() - 1)
        rules = RulePlanner(gate_first_iron=True)
        decision = rules.choose(state)
        self.assertEqual(decision.skill.name, "smelt_iron", decision.reason)
        self.assertTrue(decision.skill.args["collect_only"])
        drive(decision.skill, ex, state)
        self.assertEqual(state.count("iron_ingot"), 2)
        decision = rules.choose(state)
        self.assertEqual((decision.skill.name, decision.skill.args["item"]), ("craft_iron_gear", "shears"))

    def test_morning_shears_dispatch_to_flock_and_collect_wool_without_killing(self):
        class ShearWorld(WoolWorld):
            def interact(self, pos=None, entity_id=None, item=None, **kwargs):
                assert pos is None and item == "shears" and entity_id == 7
                self.entities[0]["sheared"] = True
                self.items["white_wool"] = self.items.get("white_wool", 0) + 3
                return {"used": True}

        world = ShearWorld(items={"stone_sword": 0, "shears": 1, "oak_planks": 3, "crafting_table": 1},
                           entities=[sheep(7, 35.5)], blocks={(35, 63, 0): "grass_block"})
        ex, state = world.session()
        memo_for(state).record_landmark("sheep_flock", (35, 64, 0))
        rules = RulePlanner(target_goal="sleep_in_bed")
        skill = rules.choose_for_objective(state).skill
        self.assertTrue(dispatch_wool(skill), skill)
        drive(skill, ex, state)
        self.assertEqual(state.count("white_wool"), 3)
        self.assertFalse(world.attacked)
        self.assertTrue(world.entities[0]["sheared"])

    def test_partial_wool_prefers_live_sheep_then_uses_landmark_at_64_blocks(self):
        for local in (True, False):
            with self.subTest(local=local):
                x = 2.5 if local else 64.5
                world = WoolWorld(items={"white_wool": 2}, entities=[sheep(7, x)],
                                  blocks={(64, 63, 0): "grass_block"})
                ex, state = world.session()
                memo_for(state).record_landmark("sheep_flock", (64, 64, 0))
                sight(world, state)
                self.assertTrue(day_bed_prep_ready(state, state.snapshot(), ()))
                drive(make("gather_food", {"for_wool": True}), ex, state)
                self.assertEqual(world.attacked, [7])
                self.assertEqual(state.count("white_wool"), 3)
                moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
                self.assertEqual((64.5, 64, 0.5) in moves, not local)

    def test_flock_memory_needs_daylight_and_a_surface_opportunity(self):
        for options, items, in_mine in (
            ({"time_of_day": 1000}, {}, False),
            ({"time_of_day": 12542}, {"white_wool": 2}, False),
            ({"time_of_day": 9000}, {"stone_sword": 0}, False),
            ({"time_of_day": 9000, "pos": (0.5, 63, 0.5)}, {}, True),
        ):
            with self.subTest(options=options, items=items, in_mine=in_mine):
                world = WoolWorld(items=items, **options)
                _, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("sheep", (35, 64, 0))
                if in_mine:
                    memo.set_mine_shaft(entry=(1, 64, 0), heading=(-1, 0), lowest_pos=(0, 63, 0))
                sight(world, state)
                self.assertFalse(day_bed_prep_ready(state, state.snapshot(), ()))
                self.assertFalse(make("gather_food", {"for_wool": True}).can_start(state))

    def test_mixed_wool_runs_goal_fallback_then_crafts_and_sleeps_at_dusk(self):
        world = WoolWorld(items={"white_wool": 1, "blue_wool": 1, "red_wool": 1,
                                "oak_planks": 3, "cooked_beef": 4},
                          blocks={(-2, 64, 0): "crafting_table"},
                          entities=[sheep(1, 2.5, color="brown"), sheep(2, 8.5, color="white"), sheep(3, 6.5)])
        world.st["armor_points"] = 3
        ex, state = world.session()
        rules = RulePlanner(target_goal="sleep_in_bed")
        memo_for(state).record_station("crafting_table", (-2, 64, 0), dimension="overworld")
        self.assertFalse(dispatch_wool(rules.choose_for_objective(state).skill))
        sight(world, state)
        skill = rules.choose_for_objective(state).skill
        self.assertTrue(dispatch_wool(skill), skill)
        steps = drive(skill, ex, state)
        self.assertEqual(world.attacked, [2, 3])
        self.assertEqual([s["same_color"] for s in steps if s["op"] == "wool_pickup"], [2, 3])
        world.st["time_of_day"] = 12541
        state.set_status(world.status())
        self.assertIsNone(rules.choose_for_objective(state).skill)
        world.st["time_of_day"] = 12542
        state.set_status(world.status())
        sleep = rules.choose_for_objective(state).skill
        self.assertIsNotNone(sleep)
        steps = drive(sleep, ex, state)
        self.assertEqual([state.count(w) for w in ("white_wool", "red_wool", "blue_wool")], [0, 1, 1])
        self.assertTrue(any(s["op"] == "verify_sleep" and s["result"]["advancement_confirmed"] for s in steps))

    def test_full_bag_clears_surplus_to_prepare_blue_wool_for_bed(self):
        for needs_dye in (False, True):
            with self.subTest(needs_dye=needs_dye):
                world = FullCraftWorld({
                    "cobblestone": 128, "raw_copper": 64, "poppy": 4,
                    "white_wool": 2, "blue_wool": 1, "blue_dye": 1 if needs_dye else 2,
                    "oak_planks": 3, **({"cornflower": 2} if needs_dye else {}),
                })
                wool = ({"gained": 1}, {"white_wool": -1, "blue_dye": -1, "blue_wool": 1})
                world.crafts.clear()
                if needs_dye:
                    world.crafts.append(({"gained": 1}, {"cornflower": -1, "blue_dye": 1}))
                world.crafts.extend((wool, wool))
                ex, state = world.session()
                self.assertEqual(world.inventory()["empty_slots"], 0)

                steps = drive(_dye_mixed_wool_for_bed(ex, state), ex)

                self.assertEqual([(step["op"], step["item"]) for step in steps], [
                    ("drop", "poppy"), *([("craft", "blue_dye")] if needs_dye else []),
                    ("craft", "blue_wool"), ("craft", "blue_wool"),
                ])
                self.assertEqual(state.count("blue_wool"), 3)
                self.assertEqual(state.count("oak_planks"), 3)
                self.assertEqual(state.count("raw_copper"), 64)
                self.assertEqual(state.count("cornflower"), int(needs_dye))

    def test_shears_only_dispatches_daylight_wool_and_funds_dusk_sleep(self):
        world = ShearDropWorld(items={"stone_sword": 0, "shears": 1, "oak_planks": 3, "crafting_table": 1},
                               entities=[sheep(1, 3.5, is_baby=True), sheep(2, 4.5, sheared=True),
                                         sheep(3, 6.5, color="white"), sheep(4, 11.5, color="white")],
                               armor_points=1)
        ex, state = world.session()
        sight(world, state)
        self.assertTrue(needs_wool_for_bed(state))
        self.assertTrue(make("gather_food", {"for_wool": True, "cook": False}).can_start(state))
        self.assertFalse(GatherFood(cook=False).can_start(state))
        rules = RulePlanner(target_goal="sleep_in_bed")
        skill = rules.choose_for_objective(state).skill
        self.assertTrue(dispatch_wool(skill), skill)
        drive(skill, ex, state)
        self.assertEqual([args["entity_id"] for op, args in world.calls if op == "interact"], [3, 4])
        self.assertEqual(world.attacked, [])
        self.assertGreaterEqual(state.count("white_wool"), 3)
        self.assertFalse(needs_wool_for_bed(state))

        world.st.update(time_of_day=12542, is_day=False)
        state.set_status(world.status())
        sleep = RulePlanner().choose(state).skill
        self.assertEqual(sleep.name if sleep else None, "sleep_in_bed")
        drive(sleep, ex, state)
        self.assertTrue(world.slept)

    def test_daylight_shearing_collects_airborne_wool_from_supported_neighbor(self):
        world = EdgeWoolWorld(items={"white_wool": 2, "shears": 1},
                              blocks={(3, 63, 0): "air"}, entities=[sheep(2, 2.8)])
        ex, state = world.session()
        sight(world, state)
        drive(make("gather_food", {"for_wool": True, "cook": False}), ex, state)
        self.assertEqual(world.attacked, [])
        self.assertEqual(state.count("white_wool"), 3)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"],
                         [(4.5, 64, 0.5)])

    def test_failed_shears_switch_to_another_sheep_without_attacking(self):
        class RejectedShearsWorld(ShearDropWorld):
            def interact(self, pos=None, entity_id=None, item=None, **kwargs):
                if item == "shears" and entity_id in (1, 2):
                    self.calls.append(("interact", {"entity_id": entity_id, "item": item}))
                    code = "cannot_interact" if entity_id == 1 else "out_of_reach"
                    raise ApiError(code, "shears rejected")
                return super().interact(pos, entity_id, item, **kwargs)

        world = RejectedShearsWorld(items={"white_wool": 2, "shears": 1},
                                    entities=[sheep(i, x) for i, x in enumerate((2.0, 2.5, 3.0, 3.5), 1)])
        ex, state = world.session()
        sight(world, state)
        drive(make("gather_food", {"for_wool": True, "cook": False}), ex, state)
        self.assertEqual([r["entity_id"] for op, r in world.calls if op == "interact"], [1, 2, 3])
        self.assertFalse(world.attacked)
        self.assertFalse(needs_wool_for_bed(state))

    def test_all_shears_rejected_never_falls_back_to_weapon(self):
        class RejectedShearsWorld(WoolWorld):
            def interact(self, pos=None, entity_id=None, item=None, **kwargs):
                assert item == "shears"
                raise ApiError("cannot_interact", "shears rejected")

        world = RejectedShearsWorld(items={"white_wool": 2, "shears": 1}, entities=[sheep(1, 2.5)])
        ex, state = world.session()
        sight(world, state)
        with self.assertRaises(EnvBlocked):
            drive(make("gather_food", {"for_wool": True, "cook": False}), ex, state)
        self.assertFalse(world.attacked)
        self.assertEqual(state.count("white_wool"), 2)

    def test_recently_sheared_target_is_skipped_even_if_scan_omits_sheared_state(self):
        class OneWoolWorld(WoolWorld):
            def interact(self, pos=None, entity_id=None, item=None, **kwargs):
                assert item == "shears"
                self.calls.append(("interact", {"entity_id": entity_id}))
                self.items["white_wool"] = self.items.get("white_wool", 0) + 1
                return {"used": True}

        world = OneWoolWorld(items={"shears": 1, "white_wool": 1}, entities=[sheep(1, 2.0)])
        ex, state = world.session()
        sight(world, state)
        drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual(state.count("white_wool"), 2)
        world.entities.append(sheep(2, 2.5))
        sight(world, state)
        drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual([r["entity_id"] for op, r in world.calls if op == "interact"], [1, 2])
        self.assertEqual(state.count("white_wool"), 3)

    def test_last_two_adults_can_be_sheared_but_not_killed_for_wool(self):
        for shears in (0, 1):
            with self.subTest(shears=shears):
                world = ShearDropWorld(items={"white_wool": 2, "shears": shears}, bred=False,
                                       entities=[sheep(1, 1.5), sheep(2, 2.5)])
                ex, state = world.session()
                sight(world, state)
                skill = make("gather_food", {"for_wool": True, "cook": False})
                if shears:
                    drive(skill, ex, state)
                    self.assertGreaterEqual(state.count("white_wool"), 3)
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertEqual(state.count("white_wool"), 2)
                self.assertEqual(world.attacked, [])
                self.assertEqual(sum(e["name"] == "sheep" for e in world.entities), 2)

    def test_daylight_shearing_aborts_if_approach_reveals_hostile(self):
        class HostileOnApproachWorld(ShearDropWorld):
            def move_to(self, *args, **kwargs):
                result = super().move_to(*args, **kwargs)
                self.entities.append(_hostile("zombie", 99, (9.5, 64, 0.5)))
                return result

        world = HostileOnApproachWorld(items={"shears": 1}, entities=[sheep(1, 6.5)])
        ex, state = world.session()
        sight(world, state)
        with self.assertRaises(EnvBlocked):
            drive(make("gather_food", {"for_wool": True, "cook": False}), ex, state)
        self.assertEqual(ex.acts, ["move_to"])

    def test_night_shears_require_a_recent_shearable_sheep_within_eight(self):
        for entities, age, expected in (
            ([], 0, False),
            ([sheep(1, 8.6), sheep(2, 4.5, is_sheared=True)], 0, False),
            ([sheep(1, 7.5)], 11, False),
            ([sheep(1, 7.5)], 0, True),
        ):
            with self.subTest(entities=entities, age=age):
                world = WoolWorld(items={"shears": 1, "oak_planks": 3, "crafting_table": 1},
                                  entities=entities, time_of_day=13000, is_day=False, armor_points=1)
                _, state = world.session()
                sight(world, state, age=age)
                planner = CampaignPlanner(mode="focus", focus_skill=SleepInBed.name)
                self.assertEqual(planner.select(state, []).skill is not None, expected)
                skill = RulePlanner(target_goal="sleep_in_bed").choose_for_objective(state).skill
                self.assertEqual(skill is not None and skill.name == SleepInBed.name, expected)

    def test_main_loop_observes_flock_before_first_successful_skill(self):
        class ClosingDayWorld(WoolWorld):
            def wait_ready(self, timeout):
                return self.status()

            def move_to(self, *args, **kwargs):
                result = super().move_to(*args, **kwargs)
                if self.items.get("white_wool") == 3:
                    self.st["time_of_day"] = 12542
                return result

        world = ClosingDayWorld(items={"white_wool": 2, "oak_planks": 3, "crafting_table": 1},
                                entities=[sheep(1, 6.5)])
        world.st["armor_points"] = 3
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule", target_goal="sleep_in_bed")
        config = LoopConfig(target_goal="sleep_in_bed", stop_on_goal=True, max_steps=30, max_seconds=5,
                            enable_monitor=False, enable_mob_relog=False, roadside_scan_interval_s=0, idle_sleep_s=0)
        result = MainLoop(world, state, ex, planner, config=config, log=lambda *_: None).run()
        self.assertEqual(result.stop_reason, "goal_reached")
        self.assertEqual(world.attacked, [1])
        self.assertTrue(world.slept)

    def test_far_or_blocked_remembered_bed_does_not_replace_missing_wool(self):
        for camp in (False, True):
            for distance in (5, 127):
                with self.subTest(camp=camp, distance=distance):
                    world = WoolWorld(items={"white_wool": 1, "black_wool": 2, "oak_planks": 3},
                                      time_of_day=15000, is_day=False, armor_points=6)
                    _, state = world.session()
                    memo = memo_for(state)
                    bed = (distance, 64, 0)
                    if camp:
                        memo.set_camp(bed, bed=bed)
                    else:
                        memo.record_station("white_bed", bed)
                    rules = RulePlanner(target_goal="sleep_in_bed")

                    if distance == 5:
                        self.assertTrue(known_bed_for_sleep(state))
                        self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name,
                                         "sleep_in_bed")
                        memo.mark_unreachable(bed, category="station", cooldown_s=90)
                    self.assertFalse(known_bed_for_sleep(state))
                    self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))

    def test_surface_bed_does_not_pull_sleep_out_of_mine_or_shelter(self):
        for sealed in (False, True):
            with self.subTest(sealed=sealed):
                world = WoolWorld(items={"white_wool": 1, "black_wool": 2, "oak_planks": 3},
                                  time_of_day=15000, is_day=False, armor_points=6)
                _, state = world.session()
                memo = memo_for(state)
                bed = (0, 94, 0)
                memo.set_camp(bed, bed=bed)
                rules = RulePlanner(target_goal="sleep_in_bed", read_block=world.get_block)
                self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name, "sleep_in_bed")
                if sealed:
                    state.set_sealed_shelter({"pos": state.pos, "dim": "overworld",
                                              "work_air": ((1, 64, 0), (2, 64, 0))})
                else:
                    memo.set_mine_shaft(entry=bed, lowest_pos=(0, 64, 0))
                for first_iron in (False, True):
                    self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot(), first_iron=first_iron))
                choice = rules.choose_for_objective(state)
                self.assertIsNone(choice.skill, choice.reason)
                memo.record_station("white_bed", (2, 64, 0))
                if sealed:
                    world.blocks.update({(1, 64, 0): "white_bed", (2, 64, 0): "white_bed"})
                self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name, "sleep_in_bed")

    def test_sleep_dispatched_before_move_away_from_bed_cools_for_sixty_seconds(self):
        for first_iron in (False, True):
            with self.subTest(first_iron=first_iron):
                world = WoolWorld(items={"white_wool": 1, "black_wool": 2, "oak_log": 1},
                                  time_of_day=15000, is_day=False, armor_points=6)
                ex, state = world.session()
                memo_for(state).record_station("white_bed", (8, 64, 0))
                rules = RulePlanner(target_goal="sleep_in_bed")
                with patch("mcagent.skills.survival_camp.monotonic", return_value=1000.0) as clock:
                    sleep = choose_sleep_priority(rules, state, state.snapshot(), first_iron=first_iron).skill
                    sleep.ready_materials_only = first_iron
                    world.st["pos"] = [135.5, 64, 0.5]
                    with self.assertRaisesRegex(Replan, "3 块同色羊毛"):
                        drive(sleep, ex, state)
                    self.assertEqual(ex.acts, [])

                    world.st["pos"] = [0.5, 64, 0.5]
                    state.set_status(world.status())
                    clock.return_value = 1059.0
                    self.assertIsNone(choose_sleep_priority(rules, state, state.snapshot()))
                    clock.return_value = 1060.0
                    self.assertEqual(choose_sleep_priority(rules, state, state.snapshot()).skill.name, "sleep_in_bed")

    def test_ready_bed_still_sleeps_after_prior_advancement(self):
        world = WoolWorld(items={"white_bed": 1}, time_of_day=12542)
        ex, state = world.session()
        rules = RulePlanner(station_client=world)
        rules.completed_advancements.add(SLEEP)
        sleep = rules.choose(state).skill
        self.assertEqual(sleep.name, "sleep_in_bed")
        with patch.object(world, "advancements", return_value=progress(SLEEP)):
            before = state.count("white_bed")
            drive(sleep, ex, state)
            self.assertTrue(world.slept)
            self.assertEqual(state.count("white_bed"), before - 1)
        self.assertIsNone(rules.choose(state).skill)

    def test_sleep_precedes_night_wait_when_hostile_is_outside_sleep_clearance(self):
        for distance in (8.6, 10):
            with self.subTest(distance=distance):
                world = WoolWorld(items={"white_bed": 1}, time_of_day=14000, is_day=False,
                                  nearest_hostile={"id": 99, "name": "zombie", "dist": distance})
                ex, state = world.session()
                rules = RulePlanner()
                self.assertEqual(choose_bed_priority(rules, state, state.snapshot(),
                                                     collect_food_first=False).skill.name, "sleep_in_bed")
                drive(rules.choose(state).skill, ex, state)
                self.assertTrue(world.slept)

    def test_sealed_wait_rechecks_sleep_before_first_wait(self):
        for items in ({"white_bed": 1}, {"white_wool": 3, "oak_planks": 3, "oak_log": 1}):
            with self.subTest(items=items):
                world = SealedBedWorld(items=items)
                ex, state = world.session()
                self.assertTrue(shelter_sleep_ready(state, state.snapshot()))
                rules = RulePlanner(read_block=world.get_block)
                shelter = NightShelter()
                rules.configure_dispatch(shelter, state)
                self.assertIsNotNone(shelter.work_ready)
                with patch("mcagent.skills.night_shelter.time.sleep", side_effect=AssertionError("先等后复核")), \
                        patch.object(shelter, "work_ready", wraps=shelter.work_ready) as work_ready:
                    self.assertEqual(drive(shelter._wait_inside(ex, state), ex, state), [])
                work_ready.assert_called_once()
                self.assertIsInstance(rules.choose(state).skill, SleepInBed)

    def test_mixed_wool_and_exterior_memo_bed_do_not_interrupt_sealed_wait(self):
        world = SealedBedWorld(items={"white_wool": 1, "black_wool": 2, "oak_planks": 3})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp((26, 64, 0), bed=(26, 64, 0))
        # The nearby remembered bed is also outside, behind the exit plug.
        for cell in ((-2, 64, 0), (-3, 64, 0)):
            memo.record_station("white_bed", cell)
            world.blocks[cell] = "white_bed"
        self.assertFalse(shelter_sleep_ready(state, state.snapshot(), read_block=world.get_block))
        rules = RulePlanner(read_block=world.get_block)
        shelter = rules.choose(state).skill
        self.assertIsInstance(shelter, NightShelter)
        with patch("mcagent.skills.night_shelter.time.sleep"), \
                patch.object(shelter, "work_ready", wraps=shelter.work_ready) as work_ready:
            wait = shelter._wait_inside(ex, state)
            try:
                self.assertEqual(next(wait)["op"], "shelter_wait")
                work_ready.assert_not_called()
            finally:
                wait.close()
        world.items["white_dye"] = 2
        state.set_inventory(world.inventory())
        self.assertTrue(shelter_sleep_ready(state, state.snapshot()))

    def test_reuses_verified_interior_memo_bed_without_materials_or_moving(self):
        world = SealedBedWorld(items={})
        for x, y, z in (world.foot, world.head):
            world.blocks[x, y, z] = "white_bed"
            del world.blocks[x, y + 1, z]
        ex, state = world.session()
        state.set_sealed_shelter({
            **state.get_sealed_shelter(),
            "exit_plan": {"bed_cells": (world.foot, world.head),
                          "seal_cells": (*world.cover, *(p for p in world.walls if p[0] < 1))},
        })
        memo_for(state).record_station("white_bed", world.foot)
        self.assertTrue(shelter_sleep_ready(state, state.snapshot(), read_block=world.get_block))
        drive(RulePlanner(read_block=world.get_block).choose(state).skill, ex, state)
        self.assertTrue(world.slept)
        self.assertEqual(ex.acts, ["interact"])

    def test_crafts_and_sleeps_within_covered_extension_of_one_cell_box(self):
        for stock in ({"crafting_table": 1}, {"oak_log": 1}):
            with self.subTest(stock=stock):
                world = SealedBedWorld(items={"white_wool": 3, "oak_planks": 3, **stock})
                ex, state = world.session()
                sleep = RulePlanner().choose(state).skill
                self.assertIsInstance(sleep, SleepInBed)
                drive(sleep, ex, state)
                self.assertTrue(world.slept)
                self.assertNotIn("move_to", ex.acts)
                self.assertEqual([tuple(args["pos"]) for op, args in world.calls
                                  if op == "place" and args["item"] == "crafting_table"], [world.foot])
                self.assertEqual({p for p, name in world.blocks.items() if name == "white_bed"}, {world.foot, world.head})
                self.assertEqual({p: world.blocks.get(p) for p in world.cover}, world.cover)
                self.assertEqual(world.blocks[world.exit], "dirt")
                self.assertEqual(state.count("oak_planks"), 0)
                self.assertNotIn(world.foot, memo_for(state).stations("crafting_table"))

    def test_held_bed_reuses_covered_pair_or_rejects_unsafe_recess(self):
        for distance, backing in ((8.1, "stone"), (8.6, "air"), (8.6, "water"), (8.0, "stone")):
            with self.subTest(distance=distance, backing=backing):
                world = SealedBedWorld(items={"white_bed": 1}, distance=distance, backing=backing)
                if backing == "stone" and distance > 8:
                    for x, y, z in (world.foot, world.head):
                        del world.blocks[x, y, z], world.blocks[x, y + 1, z]
                    ex, state = world.session()
                    # For a pit the cap is separate from the side bay.
                    state.set_sealed_shelter({**state.get_sealed_shelter(), "kind": "alcove",
                                              "exit_plan": {"seal_cells": (world.cap, world.exit, (-1, 65, 0))}})
                    drive(make("sleep_in_bed"), ex, state)
                    self.assertTrue(world.slept)
                    self.assertEqual(ex.acts, ["place", "interact"])
                else:
                    ex, state = world.session()
                    with self.assertRaises(Replan):
                        drive(make("sleep_in_bed"), ex, state)
                    self.assertEqual(ex.acts, [])

    def test_bed_recess_stops_when_backing_is_lost_mid_cut(self):
        class BreachedWorld(SealedBedWorld):
            def dig(self, pos, **kwargs):
                result = super().dig(pos, **kwargs)
                del self.blocks[3, 64, 0]
                return result

        world = BreachedWorld(items={"white_bed": 1})
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(make("sleep_in_bed"), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("white_bed"), 1)

    def test_thunderstorm_uses_local_bed_materials_during_daylight(self):
        table = (-2, 64, 1)
        world = WoolWorld(items={"white_wool": 3, "oak_planks": 3}, blocks={table: "crafting_table"},
                          thundering=True, armor_points=6, time_of_day=4000)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table)
        drive(RulePlanner().choose(state).skill, ex, state)
        self.assertTrue(world.slept)
        self.assertEqual(ex.acts, ["craft", "place", "interact"])

    def test_crafts_places_and_sleeps_on_two_cells_under_leaves(self):
        foot, head = (0, 64, 2), (0, 64, 3)
        table = (-2, 64, 0)
        leaves = (0, 66, 3)
        unrelated_cover = (1, 64, 2)

        class ForestWorld(WoolWorld):
            def place(self, item, pos=None, **kwargs):
                if item != "white_bed":
                    return super().place(item, pos=pos, **kwargs)
                # The gateway re-aims at the foot support; the player must be
                # north of it and looking predominantly south after re-aiming.
                px, _, pz = self.st["pos"]
                self_test.assertEqual(tuple(pos), foot)
                self_test.assertGreater(foot[2] + 0.5 - pz, abs(foot[0] + 0.5 - px))
                for cell in (foot, head):
                    self_test.assertNotIn(cell, self.blocks)
                receipt = FoodWorld.place(self, item, pos=pos, **kwargs)
                self.blocks[head] = item
                self.block_props[foot] = {"part": "foot", "facing": "south"}
                self.block_props[head] = {"part": "head", "facing": "south"}
                return receipt

        self_test = self
        world = ForestWorld(items={"white_wool": 5, "oak_planks": 3}, armor_points=7,
                            time_of_day=14000, is_day=False)
        world.blocks = {
            (0, 63, 0): "grass_block", (0, 63, 2): "grass_block", (0, 63, 3): "grass_block",
            (1, 62, 2): "dirt", (-1, 66, 2): "birch_leaves",
            table: "crafting_table", (-2, 63, 0): "stone",
            foot: "wildflowers", head: "wildflowers", leaves: "birch_leaves",
            unrelated_cover: "short_grass",
        }
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table)
        drive(make("sleep_in_bed"), ex, state)
        self.assertTrue(world.slept)
        self.assertEqual({cell for cell, name in world.blocks.items() if name == "white_bed"}, {foot, head})
        self.assertEqual(world.blocks[leaves], "birch_leaves")
        self.assertEqual(world.blocks[unrelated_cover], "short_grass")

    def test_bed_site_scans_one_section_and_rejects_blocked_headroom(self):
        foot, head = (5, 70, 7), (5, 70, 8)
        for roof_y in (71, 72):
            with self.subTest(roof_y=roof_y):
                gateway = _Gateway()
                gateway.position = [5.5, 70, 5.5]
                gateway.blocks.update({
                    (5, 69, 5): "grass_block", (5, 69, 7): "grass_block",
                    (5, 69, 8): "grass_block", (5, roof_y, 8): "birch_leaves",
                    (4, 68, 7): "dirt", (6, 72, 7): "birch_leaves",
                })
                client = Client(Config("http://example.invalid", "", "", max_rps=100000), log=lambda _: None)
                self.addCleanup(client.session.close)
                client._call = gateway
                state = State()
                status = state.refresh_status(client, max_age_s=0)
                ex = Executor(client, state)
                if roof_y == 71:
                    with self.assertRaises(EnvBlocked) as caught:
                        _bed_placement(ex, status)
                    self.assertEqual(caught.exception.missing_predicate, "supported_bed_space")
                else:
                    self.assertEqual(_bed_placement(ex, status), (foot, head))
                self.assertEqual(gateway.sections, {(0, 4, 0): 1})
                self.assertFalse(gateway.reads)

    def test_recovers_placed_bed_after_natural_wake(self):
        world = WoolWorld(items={"white_bed": 1}, time_of_day=14000, is_day=False)
        ex, state = world.session()
        rules = RulePlanner(station_client=world)
        drive(rules.choose(state).skill, ex, state)
        self.assertEqual(state.count("white_bed"), 0)
        self.assertIsNone(rules.choose(state).skill)
        world.st.update(is_sleeping=False, is_day=True, time_of_day=0)
        state.set_status(world.status())
        rules.completed_advancements.add(SLEEP)
        drive(rules.choose(state).skill, ex, state)
        self.assertEqual(state.count("white_bed"), 1)
        self.assertEqual(ex.acts.count("dig"), 1)

    def test_morning_top_up_matching_wool_from_a_nearby_flock(self):
        for memo_only in (False, True):
            with self.subTest(memo_only=memo_only):
                floor = {(x, 63, 0): "stone" for x in range(26, 33)}
                world = WoolWorld(items={"white_wool": 2, "cooked_beef": 4}, blocks=floor,
                                  entities=[sheep(1, 29.5, color="white"), sheep(2, 3.5, color="black")])
                ex, state = world.session()
                if memo_only:
                    memo_for(state).record_landmark("sheep_flock", (29, 64, 0))
                else:
                    sight(world, state)
                rules = RulePlanner()
                skill = choose_bed_priority(rules, state, state.snapshot(), collect_food_first=False).skill
                self.assertTrue(dispatch_wool(skill))
                drive(skill, ex, state)
                self.assertEqual(world.attacked, [1])
                self.assertEqual(state.count("white_wool"), 3)

    def test_daylight_top_up_uses_shears_instead_of_killing_sheep(self):
        world = EdgeWoolWorld(items={"white_wool": 2, "shears": 1}, entities=[sheep(2, 2.5, color="white")])
        ex, state = world.session()
        sight(world, state)
        skill = choose_bed_priority(RulePlanner(), state, state.snapshot(), collect_food_first=False).skill
        drive(skill, ex, state)
        self.assertEqual(world.attacked, [])
        self.assertTrue(world.entities[0]["sheared"])
        self.assertEqual(state.count("white_wool"), 3)

    def test_missing_table_keeps_wood_fallback_available_until_both_recipes_are_funded(self):
        world = WoolWorld(items={"white_wool": 3, "oak_log": 1}, time_of_day=9000)
        _, state = world.session()
        rules = RulePlanner(target_goal="sleep_in_bed")
        self.assertEqual(rules.choose_for_objective(state).skill.name, "gather_wood")
        world.items["oak_log"] = 2
        state.set_inventory(world.inventory())
        self.assertIsNone(rules.choose_for_objective(state).skill)

    def test_daylight_wool_health_floors(self):
        for hp in (7.99, 8, 13.99, 14):
            with self.subTest(hp=hp):
                world = WoolWorld(items={"white_wool": 2, "cooked_beef": 4}, health=hp, entities=[sheep(1, 4.5)])
                ex, state = world.session()
                sight(world, state)
                self.assertEqual(make("gather_food", {"for_wool": True}).can_start(state), hp >= 14)
                drive(make("gather_food", {"cook": False}), ex, state)
                self.assertEqual(world.attacked, [1] if hp >= 8 else [])

    def test_wool_topup_stops_at_three_but_a_nearby_herd_can_supply_more_food(self):
        for fourth_x, expected in ((11.5, [1, 2, 3]), (6.5, [1, 2, 3, 4])):
            with self.subTest(fourth_x=fourth_x):
                world = WoolWorld(entities=[sheep(i, x) for i, x in enumerate((3.5, 4.5, 5.5, fourth_x), 1)])
                ex, state = world.session()
                drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
                self.assertEqual(world.attacked, expected)
                self.assertEqual(state.count("white_wool"), len(expected))

    def test_productive_timeout_rescans_moving_sheep_beyond_six_second_cap(self):
        world = TimeoutWorld(productive=True, items={"white_wool": 2}, entities=[sheep(1, 15.5)])
        ex, state = world.session()
        sight(world, state)
        drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual([x for x, _ in world.approaches[:2]], [15.5, 16.5])
        self.assertTrue(all(6 < timeout <= 12 for _, timeout in world.approaches[:2]))
        self.assertEqual(world.attacked, [1])
        self.assertEqual(state.count("white_wool"), 3)

    def test_productive_timeout_does_not_resume_after_hurt(self):
        world = TimeoutWorld(productive=True, hurt=True, items={"white_wool": 2}, entities=[sheep(1, 15.5)])
        ex, state = world.session()
        sight(world, state)
        with self.assertRaisesRegex(Replan, "受击"):
            drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual([x for x, _ in world.approaches], [15.5])
        self.assertFalse(world.attacked)

    def test_stationary_timeout_tries_another_sheep(self):
        world = TimeoutWorld(productive=False, items={"white_wool": 2},
                             entities=[sheep(1, 15.5, color="white"), sheep(2, 8.5)])
        ex, state = world.session()
        sight(world, state)
        drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual([x for x, _ in world.approaches[:2]], [15.5, 8.5])
        self.assertEqual(world.attacked, [2])

    def test_airborne_wool_uses_a_safe_stance_or_leaves_the_drop(self):
        for support, expected in (((4, 63, 0), (4.5, 64, 0.5)),
                                  ((3, 62, 0), (3.5, 63, 0.5)), (None, None)):
            with self.subTest(support=support):
                blocks = {(3, 63, 0): "air", (4, 63, 0): "air"}
                if support is not None:
                    blocks[support] = "stone"
                world = EdgeWoolWorld(items={"white_wool": 2}, blocks=blocks, entities=[sheep(1, 2.8)])
                ex, state = world.session()
                sight(world, state)
                skill = make("gather_food", {"for_wool": True})
                if expected is None:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertNotIn("move_to", ex.acts)
                    self.assertEqual(state.count("white_wool"), 2)
                else:
                    drive(skill, ex, state)
                    self.assertEqual(state.count("white_wool"), 3)
                    self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"],
                                     [expected])

    def test_successful_direct_move_without_wool_rescans_for_pickup(self):
        class MovingDropWorld(WoolWorld):
            def _pickup_nearby_drops(self, pickup_radius=2.2):
                drop = next(e for e in self.entities if e.get("item") == "white_woolx1")
                if drop["pos"][0] == 2.8:
                    drop["pos"][0] = 4.8
                    return
                super()._pickup_nearby_drops(pickup_radius)

        world = MovingDropWorld(items={"white_wool": 2}, entities=[sheep(1, 2.8)])
        ex, state = world.session()
        sight(world, state)
        drive(make("gather_food", {"for_wool": True}), ex, state)
        self.assertEqual([args["pos"][0] for op, args in world.calls if op == "move_to"], [2.8, 4.8])
        self.assertEqual(state.count("white_wool"), 3)

    def test_failed_sheep_cools_across_runs_with_sole_target_and_expiry_fallbacks(self):
        for alternative, elapsed, expected in ((True, 50, 2), (False, 50, 1), (True, 90, 1)):
            with self.subTest(alternative=alternative, elapsed=elapsed):
                world = TimeoutWorld(productive=False, items={"white_wool": 2},
                                     entities=[sheep(1, 15.5, color="white")])
                ex, state = world.session()
                now = time.monotonic()
                with (patch("mcagent.skills.wool_hunt.monotonic", side_effect=lambda: now),
                      patch("mcagent.skills.survival_food.monotonic", side_effect=lambda: now)):
                    sight(world, state)
                    with self.assertRaises(EnvBlocked):
                        drive(make("gather_food", {"for_wool": True}), ex, state)
                    self.assertEqual([x for x, _ in world.approaches], [15.5])
                    world.entities[0]["pos"][0] = 2.5
                    if alternative:
                        world.entities.append(sheep(2, 3.5))
                    now += elapsed
                    sight(world, state)
                    drive(make("gather_food", {"for_wool": True}), ex, state)
                self.assertEqual(world.attacked, [expected])
                self.assertEqual(state.count("white_wool"), 3)

    def test_failed_shearing_rotates_across_runs_and_collects_edge_wool(self):
        world = EdgeWoolWorld(items={"white_wool": 2, "shears": 1}, time_of_day=12542,
                              blocks={(3, 63, 0): "air"}, entities=[sheep(1, 2.5)])
        ex, state = world.session()
        drive(_shear_for_wool(ex, state, "white_wool"), ex)
        world.entities.append(sheep(2, 2.8))
        drive(_shear_for_wool(ex, state, "white_wool"), ex)
        self.assertEqual([args["entity_id"] for op, args in world.calls if op == "interact"], [1, 2])
        self.assertEqual(state.count("white_wool"), 3)

    def test_same_flock_retries_after_cooldown_but_not_on_stale_or_other_scope(self):
        world = WoolWorld(items={"white_wool": 2}, entities=[sheep(1, 15.5), _hostile("zombie", 99, (21.5, 64, 0.5))])
        ex, state = world.session()
        now = 100.0
        rules = RulePlanner(clock=lambda: now)
        sight(world, state)
        skill = rules.choose(state).skill
        self.assertTrue(dispatch_wool(skill), skill)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(skill, ex, state)
        rules.record_environment_block(skill, blocked.exception, state)
        self.assertNotIn("move_to", ex.acts)
        world.entities.pop()
        now = 149.0
        sight(world, state)
        self.assertFalse(dispatch_wool(rules.choose(state).skill))
        now = 151.0
        with patch("mcagent.skills.wool_surface.monotonic", return_value=time.monotonic() + 11):
            self.assertFalse(dispatch_wool(rules.choose(state).skill))
        sight(world, state)
        state.set_status({**world.status(), "dimension": "the_nether"})
        state.set_status(world.status())
        self.assertFalse(dispatch_wool(rules.choose(state).skill))
        sight(world, state)
        retry = rules.choose(state).skill
        self.assertTrue(dispatch_wool(retry), retry)
        drive(retry, ex, state)
        self.assertEqual(world.attacked, [1])

    def test_close_flock_after_stone_tools_beats_camp_setup_before_midday(self):
        world = WoolWorld(items={"oak_planks": 16, "crafting_table": 1, "furnace": 1, "cooked_beef": 4},
                          entities=[sheep(1, 17.5)], time_of_day=1751)
        _, state = world.session()
        rules = RulePlanner()
        sight(world, state)
        self.assertEqual(rules.choose_proactive_survival(state).skill.name, "manage_camp_chest")
        world.entities[0]["pos"][0] = 16.5
        sight(world, state)
        self.assertTrue(dispatch_wool(rules.choose_proactive_survival(state).skill))

    def test_recorded_mine_exit_accepts_an_overhang_but_not_unsafe_stance(self):
        for support, feet, head in (("stone", "air", "air"), ("stone", "water", "air"),
                                    ("water", "air", "air"), ("stone", "air", "stone")):
            with self.subTest(support=support, feet=feet, head=head):
                world = WoolWorld(pos=(0.5, 63, 0.5), items={"white_wool": 2}, entities=[sheep(1, 4.5)],
                                  blocks={(0, 63, 0): "air", (0, 62, 0): "stone", (1, 63, 0): support,
                                          (1, 64, 0): feet, (1, 65, 0): head, (1, 67, 0): "dirt"})
                ex, state = world.session()
                memo_for(state).set_mine_shaft(entry=(1, 64, 0), heading=(-1, 0), lowest_pos=(0, 63, 0))
                sight(world, state)
                skill = make("gather_food", {"for_wool": True})
                if support == "stone" and feet == head == "air":
                    drive(skill, ex, state)
                    self.assertEqual(tuple(next(args["pos"] for op, args in world.calls if op == "move_to")), (1.5, 64, 0.5))
                    self.assertEqual(state.count("white_wool"), 3)
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertNotIn("move_to", ex.acts)
                self.assertNotIn("dig", ex.acts)
