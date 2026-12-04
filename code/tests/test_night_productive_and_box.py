"""Offline regressions for sealed night work, dusk crafting, and rocky shelters."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills import base as skill_base
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.shelter_work import require_shelter_worksite, shelter_crafting_table
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable, temp_station
from mcagent.skills.world_memo import reset_all_world_memos
from tests.test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain, _make_state
from tests.test_sprint15_shelter_and_fixes import _Sprint15World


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
        supports = {"stone", "dirt", "coarse_dirt", "grass_block", "crafting_table", "furnace"}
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


class _ProductiveWorld(_NightWorld):
    def __init__(self, *, blocks, items, zombie_dist=3.5, **kwargs):
        super().__init__(blocks=blocks, items=items, **kwargs)
        zombie = {"name": "zombie", "dist": zombie_dist}
        self.st.update(health=8.8, nearest_hostile=zombie)
        self.hostiles = [zombie]
        self.approach_on_sleep = False
        self.furnace_in, self.furnace_fuel, self.furnace_out = {}, {}, {}
        self.containers = {}
        self.pending_smelt = None

    window_view = _Sprint15World.window_view

    def window_act(self, target, ops, *, stop_on=None):
        if len(ops) != 1 or ops[0]["op"] != "take" or ops[0]["from"] != "fuel":
            return _Sprint15World.window_act(self, target, ops, stop_on=stop_on)
        self.calls.append(("window_act", {"target": target, "ops": ops}))
        op = ops[0]
        fuel = self.furnace_fuel[tuple(target["pos"])]
        item, count = op["item"], op["count"]
        fuel[item] -= count
        self.items[item] = self.items.get(item, 0) + count
        return self.window_view(target)

    def sleep(self, seconds):
        super().sleep(seconds)
        if self.approach_on_sleep:
            self.st["nearest_hostile"]["dist"] = 3.5
            self.approach_on_sleep = False
        if (lease := self.pending_smelt) is not None and self.now >= lease.ready_at:
            self.furnace_in[lease.pos].clear()
            self.furnace_fuel[lease.pos].clear()
            self.furnace_out[lease.pos] = {lease.expected_output: lease.count}
            self.pending_smelt = None

    def craft(self, item, count=1, *, stop_on=None):
        x, y, z = map(math.floor, self.st["pos"])
        table = any(
            self.blocks.get((x + dx, y + dy, z + dz)) == "crafting_table"
            for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)) for dy in (0, 1)
        )
        if item != "iron_boots" or count != 1 or not table or self.items.get("iron_ingot", 0) < 4:
            raise ApiError("missing_ingredients", "need four ingots and an adjacent table")
        self.calls.append(("craft", {"item": item}))
        self.items["iron_ingot"] -= 4
        self.items[item] = 1
        return {"crafted": item, "gained": 1}

    def cave(self, *, cap="stone"):
        for x, z in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            self.blocks[x, 64, z] = self.blocks[x, 65, z] = "stone"
        self.blocks.update({
            (0, 66, 0): cap, (-1, 65, 0): "crafting_table", (0, 65, -1): "furnace",
            (2, 65, 0): "crafting_table", (0, 65, 2): "furnace",  # beyond solid walls
        })
        ex, state = self.session()
        state.set_sealed_shelter({
            "pos": (0, 64, 0), "dim": "overworld", "kind": "dig3_fill1", "cap": (0, 66, 0),
            "exit_plan": {"seal_cells": ((0, 66, 0),)},
        })
        return ex, state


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
                self.assertEqual(self.planner.choose(state).skill.name, "mine_stone" if item == "wooden_pickaxe" else "night_shelter")
                if item == "stone_pickaxe":
                    state.set_inventory({"items": [{"name": item, "count": 1}, {"name": "furnace", "count": 1}]})
                    self.assertEqual(self.planner.choose(state).skill.name, "night_shelter")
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
        self.assertEqual([step["op"] for step in steps], ["dig", "place", "craft", "dig"])
        cell = tuple(steps[0]["pos"])
        self.assertIn(cell, ((-1, 86, 0), (0, 86, -1), (0, 86, 1)))
        self.assertEqual(dig.call_count, 2)
        self.assertEqual(world.blocks, {p: name for p, name in before.items() if p != cell})
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def _corner_table(self, ex, state):
        st, _ = require_shelter_worksite(ex, state)

        def work(_):
            yield {"op": "test_work"}

        yield from temp_station(ex, state, st, work=work, check=lambda: require_shelter_worksite(ex, state))

    def test_no_pick_clears_one_soft_wall_without_opening_the_seal(self):
        world, ex, state, seals = self._sealed_alcove()
        soft = {(0, 86, -1), (-1, 85, 0)}
        world.blocks.update(dict.fromkeys(soft, "dirt"))
        steps = drive(self._corner_table(ex, state), ex)
        self.assertEqual([step["op"] for step in steps], ["dig", "place", "test_work", "dig"])
        cell = tuple(steps[0]["pos"])
        self.assertIn(cell, soft)
        self.assertTrue(all(world.blocks[p] == "dirt" for p in seals))
        self.assertEqual(state.count("crafting_table"), 1)

    def test_shelter_table_observation_never_places_or_crafts(self):
        world, ex, state, _ = self._sealed_alcove()
        self.assertIsNone(shelter_crafting_table(ex, state, state.st))
        table = (-1, 86, 0)
        world.blocks[table] = "crafting_table"
        voxel_cache_for(state).invalidate(table, dimension="overworld")
        self.assertEqual(shelter_crafting_table(ex, state, state.st), table)
        self.assertEqual(ex.acts, [])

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
                    drive(self._corner_table(ex, state), ex)
                self.assertEqual(ex.acts, [])

    def test_no_pick_reuses_slot_if_health_drops_after_dig(self):
        world, ex, state, _ = self._sealed_alcove()
        world.blocks[(-1, 86, 0)] = "dirt"
        flow = self._corner_table(ex, state)
        cut = next(flow)
        self.assertEqual(cut["op"], "dig")
        cell = tuple(cut["pos"])
        world.st["health"] = 10
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertNotIn(cell, world.blocks)
        self.assertEqual(ex.acts, ["dig"])

        world.st["health"] = 14.2
        steps = drive(self._corner_table(ex, state), ex)
        self.assertEqual([step["op"] for step in steps], ["place", "test_work", "dig"])
        self.assertNotIn(cell, world.blocks)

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
                with self.assertRaises(TempStationUnavailable):
                    drive(self._corner_table(ex, state), ex)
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
        for items in ({"dirt": 10}, {"dirt": 1, "coarse_dirt": 8}):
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
                dawn_moves = [block_cell(step["pos"]) for step in steps[first_wait:] if step["op"] == "move_to"]
                self.assertEqual(dawn_moves[0], opened[-1])
                end = block_cell(world.st["pos"])
                if (opened[-1][0], opened[-1][1] + 2, opened[-1][2]) in world.blocks:
                    self.assertNotEqual(end, opened[-1])
                else:
                    self.assertEqual(end, opened[-1])
                self.assertNotIn((end[0], end[1] + 2, end[2]), world.blocks)
                self.assertIsNone(state.get_sealed_shelter())

    def test_box_at_rock_step_accepts_cover_and_retries_only_empty_placement(self):
        blocks = _rock_floor()
        del blocks[1, 63, 0]
        blocks.update({(1, 64, 0): "short_grass", (1, 65, 0): "leaf_litter", (0, 66, 0): "snow"})
        for x, z in ((-1, 0), (0, -1), (0, 1)):
            blocks[x, 64, z] = blocks[x, 65, z] = "stone"
        blocks[1, 66, 0] = "stone"
        world = _NightWorld(blocks=blocks, items={"dirt": 10, "coarse_dirt": 11}, dawn_at=25)
        world.failures = {(1, 64, 0): "empty", (1, 65, 0): "landed"}
        ex, state = world.session()
        steps = self._run(world, NightShelter(), ex, state)
        self.assertEqual([item for pos, item in world.placement_requests if pos == (1, 64, 0)], ["dirt", "coarse_dirt"])
        self.assertEqual([pos for pos, _ in world.placement_requests].count((1, 65, 0)), 1)
        self.assertIn((1, 65, 0), world.uncached)
        self.assertIn((1, 63, 0), [block_cell(step["pos"]) for step in steps if step["op"] == "move_to"])
        x, y, z = block_cell(world.st["pos"])
        self.assertGreaterEqual(y, 64)
        self.assertNotIn((x, y + 2, z), world.blocks)
        self.assertIsNone(state.get_sealed_shelter())

    def test_box_reopens_only_safe_downhill_exit_after_wall_dirt_grows_grass(self):
        blocks = _rock_floor()
        del blocks[-1, 63, 0]
        for x, z in ((1, 0), (0, -1), (0, 1)):
            for y in (64, 65, 66):
                blocks[x, y, z] = "stone"
        blocks[-2, 65, 0] = "grass_block"
        world = _NightWorld(blocks=blocks, items={"dirt": 4}, dawn_at=25)
        ex, state = world.session()
        self._run(world, NightShelter(max_wait_s=5), ex, state)
        exit_cell = (-1, 63, 0)
        upper_wall = (-1, 65, 0)
        self.assertEqual(state.get_sealed_shelter()["exit_cells"], (exit_cell,))
        self.assertEqual(world.blocks[upper_wall], "dirt")

        world.blocks[upper_wall] = "grass_block"
        world.now = world.dawn_at
        state.set_status(world.status())
        steps = self._run(world, self._choose_wait(state), ex, state)

        self.assertEqual(
            [(tuple(step["pos"]), step["result"]["dug"]) for step in steps if step["op"] == "dig"],
            [(upper_wall, "grass_block"), ((-1, 64, 0), "dirt")],
        )
        moves = [block_cell(step["pos"]) for step in steps if step["op"] == "move_to"]
        self.assertEqual(moves[0], exit_cell)
        x, y, z = block_cell(world.st["pos"])
        self.assertGreater(y, exit_cell[1])
        self.assertNotIn((x, y + 2, z), world.blocks)
        self.assertEqual(world.blocks[-1, 62, 0], "stone")
        self.assertEqual(world.blocks[-2, 65, 0], "grass_block")
        self.assertIsNone(state.get_sealed_shelter())

    def _choose_wait(self, state):
        waiting = self.planner.choose(state).skill
        self.assertIsInstance(waiting, NightShelter)
        return waiting

    def _shelter_furnace(self, items, fuel):
        world = _ProductiveWorld(blocks=_rock_floor(), items=items, dawn_at=180)
        ex, state = world.cave()
        pos = (0, 65, -1)
        state.set_sealed_shelter({**state.get_sealed_shelter(), "work_stations": {"furnace": pos}})
        world.furnace_fuel[pos] = dict(fuel)
        return world, ex, state, pos

    def test_temporary_sealed_furnace_waits_for_both_food_and_iron_batches(self):
        for name, raw, output in (
            ("gather_food", "beef", "cooked_beef"),
            ("smelt_shelter_iron", "raw_iron", "iron_ingot"),
        ):
            with self.subTest(raw=raw):
                world = _ProductiveWorld(
                    blocks=_rock_floor(), items={raw: 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1}, dawn_at=180,
                )
                world.st.update(health=20, nearest_hostile=None)
                world.hostiles.clear()
                ex, state = world.cave()
                cell = (0, 65, -1)
                world.blocks.pop(cell)
                world.blocks.update(dict.fromkeys(((0, 66, -1), (0, 65, -2), (-1, 65, -1), (1, 65, -1)), "stone"))
                origin = state.pos
                book = lease_book_for(state)

                def wait(seconds):
                    lease, = book.active_leases()
                    self.assertEqual((lease.consumer, lease.pos, lease.newly_placed), (name, cell, True))
                    world.pending_smelt = lease
                    world.sleep(seconds)

                with (
                    patch.object(book, "_clock", lambda: world.now),
                    patch("mcagent.skills.shelter_work.monotonic", lambda: world.now),
                    patch("mcagent.skills.shelter_work.sleep", side_effect=wait),
                ):
                    skill = self.planner.choose(state).skill
                    self.assertEqual(skill.name, name)
                    steps = drive(skill, ex, state)

                self.assertIn("wait_shelter_smelt", [step["op"] for step in steps])
                self.assertEqual([step["pos"] for step in steps if step["op"] in ("place", "dig")], [list(cell)] * 2)
                self.assertEqual(state.pos, origin)
                self.assertEqual(state.count(output), 1)
                self.assertEqual(state.count("furnace"), 1)
                self.assertFalse(book.active_leases())
                self.assertNotIn(cell, world.blocks)

    def test_sealed_batch_reuses_queued_fuel_and_leases_only_the_funded_input(self):
        for skill_name, raw, output, fuel, carried, batch in (
            ("gather_food", "beef", "cooked_beef", {"coal": 1}, {"charcoal": 1}, 6),
            ("gather_food", "beef", "cooked_beef", {"coal": 1}, {}, 6),
            ("gather_food", "beef", "cooked_beef", {"birch_planks": 4}, {}, 6),
            ("smelt_shelter_iron", "raw_iron", "iron_ingot", {"coal": 1}, {}, 6),
            ("smelt_shelter_iron", "raw_iron", "iron_ingot", {"oak_planks": 1}, {}, 1),
        ):
            with self.subTest(skill=skill_name, carried=carried, fuel=fuel):
                world, ex, state, pos = self._shelter_furnace({raw: 6, **carried}, fuel)
                skill = self.planner.choose(state).skill
                self.assertEqual(skill.name, skill_name)
                if skill_name == "gather_food":
                    self.assertTrue(skill.args["shelter_only"])
                drive(skill, ex, state)
                self.assertEqual(world.furnace_in[pos], {raw: batch})
                self.assertEqual(world.furnace_fuel[pos], fuel)
                self.assertEqual(state.count(raw), 6 - batch)
                self.assertEqual([req["ops"] for method, req in world.calls if method == "window_act"],
                                 [[{"op": "put", "item": raw, "count": batch, "to": "input"}]])
                lease = lease_book_for(state).get_lease(pos)
                self.assertEqual((lease.count, lease.expected_output, lease.consumer, lease.burn_fuel),
                                 (batch, output, skill_name, next(iter(fuel))))

    def test_sealed_food_collects_output_then_replaces_inadequate_fuel(self):
        for old_fuel in ("oak_planks", "bucket"):
            with self.subTest(old_fuel=old_fuel):
                world, ex, state, pos = self._shelter_furnace({"beef": 3, "coal": 1}, {old_fuel: 1})
                world.furnace_out[pos] = {"cooked_beef": 1}

                drive(self.planner.choose(state).skill, ex, state)
                self.assertEqual(state.count("cooked_beef"), 1)
                self.assertFalse(world.furnace_in.get(pos))
                self.assertIsNone(lease_book_for(state).get_lease(pos))

                drive(self.planner.choose(state).skill, ex, state)
                self.assertEqual(state.count(old_fuel), 1)
                self.assertEqual(world.furnace_in[pos], {"beef": 3})
                self.assertEqual(world.furnace_fuel[pos].get("coal"), 1)
                self.assertEqual(lease_book_for(state).get_lease(pos).count, 3)

    def test_sealed_food_cools_blocked_furnace_without_mutating_its_slots(self):
        for occupied, fuel, carried in ((True, {"coal": 1}, {"coal": 1}), (False, {"bucket": 1}, {})):
            with self.subTest(occupied=occupied):
                world, ex, state, pos = self._shelter_furnace({"beef": 2, **carried}, fuel)
                old_input = {"raw_iron": 1} if occupied else {}
                world.furnace_in[pos] = dict(old_input)
                cache = voxel_cache_for(state)
                with patch.object(cache, "_clock", lambda: world.now):
                    skill = self.planner.choose(state).skill
                    self.assertEqual(skill.name, "gather_food")
                    with self.assertRaises(Replan):
                        drive(skill, ex, state)

                    self.assertEqual(world.furnace_in[pos], old_input)
                    self.assertEqual(world.furnace_fuel[pos], fuel)
                    self.assertIsNone(lease_book_for(state).get_lease(pos))
                    self.assertNotIn("window/act", ex.acts)
                    world.now = 15
                    self.assertFalse(skill.can_start(state))
                    self._choose_wait(state)

                    world.now = 121
                    world.furnace_in[pos].clear()
                    world.furnace_fuel[pos] = {"charcoal": 1}
                    self.assertEqual((retry := self.planner.choose(state).skill).name, "gather_food")
                    drive(retry, ex, state)
                    self.assertEqual(world.furnace_in[pos], {"beef": 2})

    def _produce_at_local_stations(self, world, ex, state, *, furnace):
        book = lease_book_for(state)
        first_act = len(ex.acts)
        first_call = len(world.calls)
        stance = tuple(world.st["pos"])
        with (
            patch.object(book, "_clock", lambda: world.now),
            patch("mcagent.skills.shelter_work.monotonic", side_effect=lambda: world.now),
        ):
            craft = self.planner.choose(state).skill
            self.assertEqual((craft.name, craft.args["item"]), ("craft_iron_gear", "iron_boots"))
            drive(craft, ex, state)
            self.assertEqual(state.count("iron_boots"), 1)
            self.assertEqual(state.count("iron_ingot"), 3)

            for name, raw, output in (
                ("gather_food", "beef", "cooked_beef"),
                ("smelt_shelter_iron", "raw_iron", "iron_ingot"),
            ):
                with self.subTest(batch=raw):
                    work = self.planner.choose(state).skill
                    self.assertEqual(work.name, name)
                    before = state.count(output)
                    drive(work, ex, state)
                    self.assertEqual(world.furnace_in[furnace], {raw: 1})
                    self.assertEqual(world.furnace_fuel[furnace], {"coal": 1})
                    self.assertEqual(state.count(raw), 0)
                    self.assertEqual(state.count(output), before)
                    lease = book.get_lease(furnace)
                    self.assertIsNotNone(lease)
                    self.assertEqual((lease.consumer, lease.expected_output), (name, output))
                    self.assertGreater(lease.ready_at, world.now)
                    self.assertLess(lease.ready_at - world.now, 15)
                    world.pending_smelt = lease

                    self._run(world, self._choose_wait(state), ex, state)
                    self.assertEqual(world.now, lease.ready_at)
                    self.assertEqual(world.furnace_out[furnace], {output: 1})
                    self.assertEqual(state.count(output), before)
                    pickup = self.planner.choose(state).skill
                    self.assertEqual(pickup.name, name)
                    drive(pickup, ex, state)
                    self.assertEqual(state.count(output), before + 1)
                    self.assertEqual(world.furnace_out[furnace].get(output, 0), 0)
                    self.assertIsNone(book.get_lease(furnace))

        calls = world.calls[first_call:]
        self.assertEqual({tuple(req["target"]["pos"]) for op, req in calls if op.startswith("window_")}, {furnace})
        self.assertEqual(
            [(op["from"], op["item"], op["count"])
             for method, req in calls if method == "window_act" for op in req["ops"] if op["op"] == "take"],
            [("output", "cooked_beef", 1), ("output", "iron_ingot", 1)],
        )
        self.assertTrue({"dig", "move_to", "control", "place"}.isdisjoint(ex.acts[first_act:]))
        self.assertEqual(tuple(world.st["pos"]), stance)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_low_health_cave_wakes_from_refreshed_stock_and_finishes_local_work(self):
        world = _ProductiveWorld(blocks=_rock_floor(), items={"stone_pickaxe": 1})
        ex, state = world.cave()
        waiting = self._choose_wait(state)
        world.items.update(iron_ingot=7, beef=1, raw_iron=1, coal=2)
        self.assertEqual(state.count("iron_ingot"), 0)
        self._run(world, waiting, ex, state)
        self.assertEqual(world.now, 15)
        self.assertEqual(state.count("iron_ingot"), 7)
        self.assertEqual(
            state.get_sealed_shelter()["work_stations"],
            {"crafting_table": (-1, 65, 0), "furnace": (0, 65, -1)},
        )
        self._produce_at_local_stations(world, ex, state, furnace=(0, 65, -1))
        self.assertEqual(world.blocks[(0, 66, 0)], "stone")
        self._choose_wait(state)
        self.assertTrue({"dig", "move_to", "control", "place"}.isdisjoint(ex.acts))

    def test_real_box_supports_carried_or_existing_workstations_and_keeps_them_at_dawn(self):
        for reuse_table in (False, True):
            with self.subTest(reuse_table=reuse_table):
                blocks = _rock_floor()
                items = {"dirt": 10, "furnace": 1, "iron_ingot": 7, "beef": 1, "raw_iron": 1, "coal": 2}
                if reuse_table:
                    blocks[(-1, 65, 0)] = "crafting_table"
                else:
                    items["crafting_table"] = 1
                world = _ProductiveWorld(blocks=blocks, items=items, zombie_dist=20.0)
                world.approach_on_sleep = True  # build with clear space; wake with the zombie at 3.5
                ex, state = world.session()
                self._run(world, self._choose_wait(state), ex, state)
                self.assertEqual(world.now, 15)
                self.assertEqual(state.snapshot()["nearest_hostile"]["dist"], 3.5)
                info = state.get_sealed_shelter()
                self.assertEqual(info["kind"], "surface_box")
                stations = info["work_stations"]
                self.assertEqual(set(stations), {"crafting_table", "furnace"})
                for kind, cell in stations.items():
                    x, y, z = cell
                    self.assertEqual(world.blocks[cell], kind)
                    self.assertEqual(abs(x) + abs(z), 1)
                    self.assertNotEqual(cell[::2], info["exit_cells"][0][::2])
                    if kind == "crafting_table" and reuse_table:
                        self.assertEqual(cell, (-1, 65, 0))
                        self.assertNotIn((cell, kind), world.placement_requests)
                    else:
                        self.assertIn((cell, kind), world.placement_requests)
                        self.assertEqual(world.blocks[x, y - 1, z], "stone")
                        self.assertEqual(state.count(kind), 0)
                self._produce_at_local_stations(world, ex, state, furnace=stations["furnace"])

                # Even with a pick and clearance now, no work remains except waiting for dawn.
                world.items["stone_pickaxe"] = 1
                world.st["health"] = 20.0
                del world.st["nearest_hostile"]
                world.hostiles.clear()
                state.set_status(world.status())
                state.set_inventory(world.inventory())
                steps = self._run(world, self._choose_wait(state), ex, state)
                self.assertGreaterEqual(world.now, world.dawn_at)
                self.assertIsNone(state.get_sealed_shelter())
                self.assertIn(block_cell(next(step["pos"] for step in steps if step["op"] == "move_to")),
                              info["exit_cells"])
                x, y, z = block_cell(world.st["pos"])
                self.assertNotIn((x, y + 2, z), world.blocks)
                for kind, cell in stations.items():
                    self.assertEqual(world.blocks[cell], kind)
                    self.assertNotIn(cell, {tuple(step["pos"]) for step in steps if step["op"] == "dig"})

    def test_wake_denials_leave_room_sealed_and_no_material_skips_station_scans(self):
        for risk in ("no_material", "hidden_creeper", "recent_hurt", "broken_seal", "critical_health"):
            with self.subTest(risk=risk):
                items = {} if risk == "no_material" else {"raw_iron": 1, "coal": 1}
                world = _ProductiveWorld(blocks=_rock_floor(), items=items)
                if risk == "critical_health":
                    world.st["health"] = 3.9
                if risk == "hidden_creeper":
                    world.hostiles.append({"name": "creeper", "dist": 8.0})
                ex, state = world.cave(cap="air" if risk == "broken_seal" else "stone")
                if risk == "recent_hurt":
                    state.last_hurt_at = 95.1
                    state.last_hurt_info = {"source": "mob_attack"}
                # The status timestamp advances during the poll, while hurt is still just under 5 s old.
                with (
                    patch("mcagent.runtime.time.monotonic", side_effect=lambda: 100 + world.now / 1000),
                    patch.object(world, "get_block", wraps=world.get_block) as block_reads,
                    patch.object(world, "find_blocks", wraps=world.find_blocks) as block_search,
                ):
                    steps = self._run(world, NightShelter(max_wait_s=16), ex, state)
                self.assertEqual(world.now, 16)
                self.assertIn("shelter_wait", [step["op"] for step in steps])
                self.assertIsNotNone(state.get_sealed_shelter())
                self.assertEqual(ex.acts, [])
                if risk == "no_material":
                    block_search.assert_not_called()
                    self.assertLessEqual({tuple(call.args[0]) for call in block_reads.call_args_list}, {(0, 66, 0)})

    def test_optional_furnace_placement_failure_still_completes_the_box(self):
        world = _ProductiveWorld(
            blocks=_rock_floor(), items={"dirt": 10, "furnace": 1, "raw_iron": 1, "coal": 1},
            zombie_dist=6.5, dawn_at=25,
        )
        ex, state = world.session()
        place = world.place
        refused = []

        def reject_furnace(item, pos=None, *, stop_on=None):
            if item == "furnace":
                refused.append(tuple(pos))
                raise ApiError("no_support", "station placement refused")
            return place(item, pos, stop_on=stop_on)

        # Give the dawn exit a clear exterior without changing the construction setup.
        world.st.pop("nearest_hostile")
        world.hostiles.clear()
        state.set_status(world.status())
        with patch.object(world, "place", side_effect=reject_furnace):
            steps = self._run(world, self._choose_wait(state), ex, state)
        self.assertTrue(refused)
        self.assertTrue(all(world.blocks.get(cell) == "dirt" for cell in refused))
        self.assertIn("shelter_wait", [step["op"] for step in steps])
        self.assertGreaterEqual(world.now, world.dawn_at)
        self.assertNotIn("window/view", ex.acts)
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertIsNone(state.get_sealed_shelter())

    def test_due_local_output_beats_craft_but_cannot_be_taken_after_losing_stance(self):
        for name, raw, output in (
            ("gather_food", "beef", "cooked_beef"),
            ("smelt_shelter_iron", "raw_iron", "iron_ingot"),
        ):
            with self.subTest(batch=raw):
                world = _ProductiveWorld(blocks=_rock_floor(), items={"iron_ingot": 7})
                ex, state = world.cave()
                furnace = (0, 65, -1)
                state.set_sealed_shelter({
                    **state.get_sealed_shelter(), "work_stations": {"furnace": furnace, "crafting_table": (-1, 65, 0)},
                })
                self.assertEqual(self.planner.choose(state).skill.name, "craft_iron_gear")
                book = lease_book_for(state)
                book.register_lease(furnace, input_item=raw, expected_output=output, count=1, ready_at=0, consumer=name)
                world.furnace_out[furnace] = {output: 1}
                pickup = self.planner.choose(state).skill
                self.assertEqual(pickup.name, name)
                self.assertFalse(pickup.step(ex, state))
                self.assertEqual(pickup.last["op"], "window_view")
                world.st["pos"] = [4.5, 64.0, 0.5]
                with self.assertRaises(Replan):
                    drive(pickup, ex, state)
                self.assertEqual(world.furnace_out[furnace], {output: 1})
                self.assertNotIn("window/act", ex.acts)
