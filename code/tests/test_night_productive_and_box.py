"""Offline regressions for dusk pick crafting, shelter handoff and rocky shelters."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base as skill_base
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.shelter_work import shelter_crafting_table
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import reset_all_world_memos
from tests.test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain, _make_state


def _rock_floor():
    return {(x, y, z): "stone" for x in range(-4, 5) for z in range(-4, 5) for y in range(60, 64)}


class _NightWorld(_ShelterGridWorld):
    def __init__(self, *, blocks, items, dawn_at=90):
        super().__init__(blocks=blocks, items=items)
        self.now = 0.0
        self.dawn_at = dawn_at
        self.failures = {}
        self.placement_requests = []
        self.uncached = []

    def status(self, timeout=10):
        dawn = self.now >= self.dawn_at
        return {**self.st, "pos": list(self.st["pos"]), "is_day": dawn, "time_of_day": 23650 if dawn else 18000}

    def sleep(self, seconds):
        self.now += seconds

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "held": self.st.get("held")}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand" and item.endswith("_pickaxe"):
            self.st["held"]["durability"] = [100, 131]
        return result

    def get_block(self, pos, *, use_cache=True):
        if not use_cache:
            self.uncached.append(tuple(pos))
        return super().get_block(pos, use_cache=use_cache)

    def place(self, item, pos=None, *, stop_on=None):
        target = tuple(pos)
        self.placement_requests.append((target, item))
        supports = {"stone", "dirt", "cobblestone", "grass_block", "crafting_table"}
        if not any(self.blocks.get(tuple(a + b for a, b in zip(target, delta))) in supports
                   for delta in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
            raise ApiError("no_support", f"no face-adjacent support at {target}")
        failed = self.failures.pop(target, None)
        if failed != "empty":
            result = super().place(item, pos, stop_on=stop_on)
        if failed:
            raise ApiError("place_failed", "blockUpdate timeout")
        return result

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item}))
        if item != "stone_pickaxe" or not self.find_blocks(types=["crafting_table"], radius=4, limit=1)["blocks"]:
            raise ApiError("no_recipe", "test recipe needs the existing table")
        self.items["cobblestone"] -= 3
        self.items["stick"] -= 2
        self.items[item] = 1
        return {"crafted": item, "gained": 1}


class NightProductiveAndBoxTests(unittest.TestCase):
    def setUp(self):
        cooldown = patch.dict(skill_base._COOLDOWN, clear=True)
        cooldown.start()
        self.addCleanup(cooldown.stop)
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)
        self.planner = RulePlanner()

    def _run(self, world, skill, ex, state):
        clock = SimpleNamespace(monotonic=lambda: world.now, sleep=world.sleep)
        refresh_status = state.refresh_status
        with (
            patch("mcagent.skills.night_shelter.time", clock),
            patch.object(state, "refresh_status", side_effect=lambda client, **_: refresh_status(client, max_age_s=0)),
        ):
            steps = drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        return steps

    def test_dusk_crafts_available_pick_before_mining_without_starting_shelter_early(self):
        for items, item in (({"oak_log": 3}, "wooden_pickaxe"),
                            ({"wooden_pickaxe": 1, "cobblestone": 3, "birch_log": 2}, "stone_pickaxe")):
            with self.subTest(item=item):
                state = _make_state(items=items, is_day=True, time_of_day=11800)
                chosen = self.planner.choose_survival_or_safe_mode(state).skill
                self.assertEqual((chosen.name, chosen.args["item"]), ("craft_gear", item))
                state.set_status({**state.snapshot(), "time_of_day": 18000, "is_day": False})
                self.assertEqual(self.planner.choose(state).skill.args["item"], item)
                state.set_inventory({"items": [{"name": item, "count": 1}]})
                self.assertEqual(self.planner.choose(state).skill.name, "mine_stone" if item == "wooden_pickaxe" else "smelt_iron")
                if item == "stone_pickaxe":
                    state.set_status({**state.snapshot(), "time_of_day": 11800, "is_day": True})
                    self.assertEqual(self.planner.choose(state).skill.name, "smelt_iron")

    def test_precraft_does_not_override_close_hostile_guard(self):
        for dist, expected in ((9.9, "night_shelter"), (10.0, "craft_gear")):
            state = _make_state(items={"oak_log": 3}, nearest_hostile={"name": "zombie", "dist": dist})
            self.assertEqual(self.planner.choose(state).skill.name, expected)

    def test_wait_checks_at_intervals_and_hands_off_after_cooldown(self):
        world = _NightWorld(blocks=_flat_terrain(y3_block="stone"), items={"stone_pickaxe": 1, "dirt": 4})
        ex, state = world.session()
        with patch("mcagent.skills.base.time", SimpleNamespace(time=lambda: world.now)):
            self.planner.registry["mine_stone"](count=12).mark_failed(cooldown_s=35)
            self.planner.registry["smelt_iron"](count=6).mark_failed(cooldown_s=35)
            first = self.planner.choose(state).skill
            self.assertIsInstance(first, NightShelter)
            self._run(world, first, ex, state)
            self.assertEqual(world.now, 45)
            info = state.get_sealed_shelter()
            seal = tuple(info["cap"])
            self.assertEqual(world.blocks[seal], "dirt")
            chosen = self.planner.choose(state).skill
            self.assertEqual(chosen.name, "mine_stone")
            drive(chosen, ex, state)
        self.assertGreater(state.count("cobblestone"), 0)
        self.assertEqual(world.blocks[seal], "dirt")
        self.assertTrue(state.is_in_sealed_shelter())

    def test_no_pick_three_planks_can_reuse_an_observed_interior_table(self):
        blocks = _flat_terrain()
        blocks[-1, 61, 0] = "crafting_table"
        world = _NightWorld(blocks=blocks, items={"oak_planks": 3, "stick": 2, "cobblestone": 3, "dirt": 3})
        ex, state = world.session()
        self._run(world, NightShelter(), ex, state)
        self.assertEqual(world.now, 15)
        seal = tuple(state.get_sealed_shelter()["cap"])
        chosen = self.planner.choose(state).skill
        self.assertEqual((chosen.name, chosen.args["item"]), ("craft_gear", "stone_pickaxe"))
        self.assertEqual([step["op"] for step in drive(chosen, ex, state)], ["craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(world.blocks[seal], "dirt")

    def _sealed_alcove(self, *, items=None, **status):
        blocks = {(x, y, z): "stone" for x in range(-2, 3) for y in range(84, 88) for z in range(-2, 3)}
        seals = ((1, 85, 0), (1, 86, 0))
        for y in (85, 86):
            del blocks[0, y, 0], blocks[2, y, 0]
            blocks[1, y, 0] = "dirt"
        if items is None:
            items = {"crafting_table": 1, "stick": 2, "cobblestone": 3}
        world = _NightWorld(blocks=blocks, items=items)
        world.st.update(pos=[0.5, 85.0, 0.5], health=14.2)
        world.st.update(status)
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": "alcove", "dim": "overworld", "pos": state.pos, "cap": seals[-1],
            "exit_cells": ((2, 85, 0),), "exit_plan": {"seal_cells": seals},
        })
        return world, ex, state, seals

    def test_sealed_stone_alcove_hand_digs_one_station_and_replaces_lost_pick(self):
        world, ex, state, _ = self._sealed_alcove()
        before = dict(world.blocks)
        chosen = self.planner.choose(state).skill
        self.assertEqual((chosen.name, chosen.args["item"]), ("craft_gear", "stone_pickaxe"))
        with patch.object(world, "dig", wraps=world.dig) as dig:
            steps = drive(chosen, ex, state)
        self.assertEqual([step["op"] for step in steps], ["dig", "place", "craft"])
        cell = tuple(steps[0]["pos"])
        self.assertIn(cell, ((-1, 86, 0), (0, 86, -1), (0, 86, 1)))
        dig.assert_called_once_with(list(cell), collect=False, stop_on=("hurt", "death"))
        self.assertEqual(world.blocks, {**before, cell: "crafting_table"})
        self.assertEqual(state.get_sealed_shelter()["work_stations"]["crafting_table"], cell)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_no_pick_prefers_supported_eye_level_soft_wall(self):
        world, ex, state, _ = self._sealed_alcove()
        soft_wall = (0, 86, -1)
        world.blocks.update({soft_wall: "dirt", (-1, 85, 0): "dirt"})
        before = dict(world.blocks)
        steps = drive(shelter_crafting_table(ex, state), ex)
        self.assertEqual([step["op"] for step in steps], ["dig", "place"])
        self.assertEqual(world.blocks, {**before, soft_wall: "crafting_table"})

    def test_no_pick_station_rejects_unsafe_shelter(self):
        for case in ("low_health", "hostile", "surface_box", "broken_seal"):
            with self.subTest(case=case):
                world, ex, state, seals = self._sealed_alcove(
                    **({"health": 10} if case == "low_health" else
                       {"nearest_hostile": {"name": "zombie", "dist": 4}} if case == "hostile" else {})
                )
                if case == "surface_box":
                    state.set_sealed_shelter({**state.get_sealed_shelter(), "kind": case})
                elif case == "broken_seal":
                    del world.blocks[seals[0]]
                with self.assertRaises(Replan):
                    drive(shelter_crafting_table(ex, state), ex)
                self.assertEqual(ex.acts, [])

    def test_no_pick_reuses_slot_if_health_drops_after_dig(self):
        world, ex, state, _ = self._sealed_alcove()
        flow = shelter_crafting_table(ex, state)
        cut = next(flow)
        self.assertEqual(cut["op"], "dig")
        cell = tuple(cut["pos"])
        world.st["health"] = 10
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertNotIn(cell, world.blocks)
        self.assertEqual(ex.acts, ["dig"])

        world.st["health"] = 14.2
        steps = drive(shelter_crafting_table(ex, state), ex)
        self.assertEqual([step["op"] for step in steps], ["place"])
        self.assertEqual(world.blocks[cell], "crafting_table")

    def test_no_pick_station_does_not_punch_stone_without_materials_or_cover(self):
        for case in ("no_pick_recipe", "open_backing", "non_stone_wall"):
            with self.subTest(case=case):
                items = {"crafting_table": 1, "cobblestone": 3} if case == "no_pick_recipe" else None
                world, ex, state, _ = self._sealed_alcove(items=items)
                if case == "open_backing":
                    for y in (85, 86):
                        for x, z in ((-2, 0), (0, -2), (0, 2)):
                            del world.blocks[x, y, z]
                elif case == "non_stone_wall":
                    world.blocks[0, 86, -1] = "andesite"
                with self.assertRaises(EnvBlocked):
                    drive(shelter_crafting_table(ex, state), ex)
                self.assertEqual(ex.acts, [])

    def test_other_nearer_mob_does_not_hide_creeper_from_wake_check(self):
        world = _NightWorld(blocks=_flat_terrain(), items={"stone_pickaxe": 1, "dirt": 4}, dawn_at=45)
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 6}
        world.hostiles = [{"name": "creeper", "dist": 7}]
        ex, state = world.session()
        self._run(world, NightShelter(), ex, state)
        self.assertGreaterEqual(world.now, 45)
        self.assertIsNone(state.get_sealed_shelter())

    def test_box_on_rock_uses_supported_roof_and_dismantles_one_wall(self):
        for items in ({"cobblestone": 10}, {"dirt": 1, "cobblestone": 8}):
            with self.subTest(items=items):
                world = _NightWorld(blocks=_rock_floor(), items=items, dawn_at=25)
                ex, state = world.session()
                steps = self._run(world, NightShelter(), ex, state)
                first_wait = next(i for i, step in enumerate(steps) if step["op"] == "shelter_wait")
                boundary = {(dx, y, dz) for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)) for y in (64, 65)}
                self.assertLessEqual(boundary | {(0, 66, 0)},
                                     {tuple(step["pos"]) for step in steps[:first_wait] if step["op"] == "place"})
                opened = [tuple(step["pos"]) for step in steps[first_wait:] if step["op"] == "dig"]
                self.assertEqual(len(opened), 2)
                self.assertEqual(opened[0][::2], opened[1][::2])
                self.assertEqual(tuple(map(math.floor, world.st["pos"])), opened[-1])
                self.assertIsNone(state.get_sealed_shelter())

    def test_box_at_rock_step_accepts_cover_and_retries_only_empty_placement(self):
        blocks = _rock_floor()
        del blocks[1, 63, 0]
        blocks.update({(1, 64, 0): "short_grass", (1, 65, 0): "leaf_litter", (0, 66, 0): "snow"})
        for x, z in ((-1, 0), (0, -1), (0, 1)):
            blocks[x, 64, z] = blocks[x, 65, z] = "stone"
        blocks[1, 66, 0] = "stone"
        world = _NightWorld(blocks=blocks, items={"dirt": 10, "cobblestone": 11}, dawn_at=25)
        world.failures = {(1, 64, 0): "empty", (1, 65, 0): "landed"}
        ex, state = world.session()
        self._run(world, NightShelter(), ex, state)
        self.assertEqual([item for pos, item in world.placement_requests if pos == (1, 64, 0)], ["dirt", "cobblestone"])
        self.assertEqual([pos for pos, _ in world.placement_requests].count((1, 65, 0)), 1)
        self.assertIn((1, 65, 0), world.uncached)
        self.assertEqual(tuple(map(math.floor, world.st["pos"])), (1, 63, 0))
        self.assertIsNone(state.get_sealed_shelter())
