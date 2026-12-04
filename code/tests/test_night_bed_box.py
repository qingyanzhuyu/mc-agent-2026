"""Build, sleep and leave a bed shelter through the real skill dispatch."""

import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.survival_camp import SleepInBed
from mcagent.skills.testing import GridWorld, drive
from tests.test_night_productive_and_box import _NightWorld, _rock_floor
from tests.test_night_shelter_and_speed import _flat_terrain


class BedWorld(_NightWorld):
    slept = False

    def craft(self, item, count=1, *, stop_on=None):
        if item == "white_bed":
            x, y, z = map(math.floor, self.st["pos"])
            assert any(self.blocks.get((x + dx, y, z + dz)) == "crafting_table"
                       for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            needs = {"white_wool": 3, "oak_planks": 3}
        elif item == "crafting_table":
            needs = {"oak_planks": 4}
        elif item == "oak_planks":
            needs = {"oak_log": 1}
        else:
            return super().craft(item, count, stop_on=stop_on)
        for name, qty in needs.items():
            assert self.items[name] >= qty
            self.items[name] -= qty
        gained = 4 if item == "oak_planks" else 1
        self.items[item] = self.items.get(item, 0) + gained
        return {"crafted": item, "gained": gained}

    def place(self, item, pos=None, *, stop_on=None):
        if item != "white_bed":
            x, y, z = pos
            assert any(self.blocks.get((x + dx, y + dy, z + dz)) in {
                "stone", "dirt", "grass_block", "oak_planks", "crafting_table"
            } for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))
            return GridWorld.place(self, item, pos, stop_on=stop_on)
        stand = tuple(map(math.floor, self.st["pos"]))
        foot = tuple(pos)
        dx, dy, dz = (b - a for a, b in zip(stand, foot))
        assert dy == 0 and abs(dx) + abs(dz) == 1
        head = (foot[0] + dx, foot[1], foot[2] + dz)
        for x, y, z in (foot, head):
            assert self.blocks.get((x, y, z), "air") == "air"
            assert self.blocks.get((x, y + 1, z), "air") == "air"
            assert self.blocks.get((x, y - 1, z)) in {"stone", "grass_block", "dirt"}
        result = GridWorld.place(self, item, pos, stop_on=stop_on)
        self.blocks[head] = item
        return result

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        assert self.status()["is_day"] is False and self.blocks[tuple(pos)] == "white_bed"
        self.slept = True
        self.st["is_sleeping"] = False
        self.now = self.dawn_at  # Model a completed server-side skip before the next status.
        return {"slept": True}

    def advancements(self, status="completed", include_recipes=False):
        rows = [{"id": "minecraft:adventure/sleep_in_bed", "status": "completed"}] if self.slept else []
        return {"ready": True, "advancements": rows}

    def get_entities(self, radius=32, types=None):
        if self.slept and types is None:
            # Leave the bed in place so the dawn exit must not select the bed corridor.
            return {"entities": [{"name": "zombie", "dist": 6.0}]}
        return super().get_entities(radius, types)


class NightBedBoxTests(unittest.TestCase):
    def _run(self, world, skill, ex, state):
        with (patch("mcagent.skills.night_shelter.time.monotonic", side_effect=lambda: world.now),
              patch("mcagent.skills.night_shelter.time.sleep", side_effect=world.sleep)):
            return drive(skill, ex, state)

    def _skip_night(self, world, kind, *, craft):
        ex, state = world.session()
        steps = self._run(world, NightShelter(), ex, state)
        self.assertNotIn("shelter_wait", [step["op"] for step in steps])
        self.assertTrue(state.is_in_sealed_shelter())
        info = state.get_sealed_shelter()
        self.assertEqual(info["kind"], kind)
        stand = tuple(info["pos"])
        foot, head = info["exit_plan"]["bed_cells"]
        self.assertEqual(tuple(2 * b - a for a, b in zip(stand, foot)), head)
        air = {(x, y + dy, z) for x, y, z in (stand, foot, head) for dy in (0, 1)}
        shell = {(x + dx, y + dy, z + dz) for x, y, z in air for dx, dy, dz in (
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        )} - air
        self.assertTrue(all(world.blocks.get(cell, "air") == "air" for cell in air))
        self.assertTrue(all(world.blocks.get(cell, "air") != "air" for cell in shell))
        if craft:
            table = info["work_stations"]["crafting_table"]
            self.assertIn(table, shell)
            self.assertEqual(world.blocks[table], "crafting_table")
        decision = RulePlanner().choose(state)
        self.assertIsInstance(decision.skill, SleepInBed)
        before = len(ex.acts)
        steps = drive(decision.skill, ex, state)
        self.assertEqual(ex.acts[before:], (["craft"] if craft else []) + ["place", "interact"])
        self.assertTrue(world.slept)
        self.assertTrue(world.status()["is_day"])
        self.assertEqual(tuple(map(math.floor, world.st["pos"])), stand)
        self.assertEqual(world.blocks[foot], world.blocks[head])
        self.assertTrue(next(step["result"]["advancement_confirmed"] for step in steps if step["op"] == "verify_sleep"))
        self._run(world, NightShelter(), ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertNotIn(tuple(map(math.floor, world.st["pos"])), (stand, foot, head))
        self.assertEqual(world.blocks[foot], "white_bed")

    def test_surface_wool_and_log_make_bed_after_sealing(self):
        world = BedWorld(blocks=_rock_floor(), items={"white_wool": 3, "oak_planks": 3, "oak_log": 1, "dirt": 20})
        self._skip_night(world, "surface_box", craft=True)

    def test_surface_uses_surplus_planks_without_spending_bed_planks(self):
        world = BedWorld(blocks=_rock_floor(), items={
            "white_wool": 3, "oak_planks": 7, "crafting_table": 1, "dirt": 15,
        })
        self._skip_night(world, "surface_box", craft=True)

    def test_underlying_soft_ground_allows_sealed_pit_bed_room(self):
        world = BedWorld(blocks=_flat_terrain(), items={"white_wool": 3, "oak_planks": 3, "crafting_table": 1, "dirt": 1})
        world.st["nearest_hostile"] = {"name": "creeper", "dist": 15.4}
        self._skip_night(world, "dig3_fill1", craft=True)

    def test_held_bed_does_not_require_table_inputs(self):
        self._skip_night(BedWorld(blocks=_rock_floor(), items={"white_bed": 1, "dirt": 20}), "surface_box", craft=False)

    def test_abort_at_final_placement_keeps_dawn_exit(self):
        world = BedWorld(blocks=_rock_floor(), items={"white_bed": 1, "dirt": 20})
        ex, state = world.session()
        skill = NightShelter()

        def through_last_placement():
            # Open terrain needs nineteen shell blocks and one roof brace.
            while world.items["dirt"] and not skill.step(ex, state):
                yield skill.last

        drive(through_last_placement(), ex)
        skill.abort()
        self.assertEqual(world.items["dirt"], 0)
        self.assertTrue(state.is_in_sealed_shelter())
        world.now = world.dawn_at
        self._run(world, NightShelter(), ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertNotEqual(tuple(map(math.floor, world.st["pos"])), (0, 64, 0))

    def test_preflight_rejections_keep_single_cell_shelter(self):
        for reason in ("footing", "shell_stock", "table_stock", "near_hostile"):
            with self.subTest(reason=reason):
                blocks = _rock_floor()
                if reason == "footing":
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        del blocks[2 * dx, 63, 2 * dz]
                items = {"white_wool": 3, "oak_planks": 3, "dirt": 10 if reason == "shell_stock" else 20}
                if reason != "table_stock":
                    items["crafting_table"] = 1
                world = BedWorld(blocks=blocks, items=items, dawn_at=600)
                if reason == "near_hostile":
                    world.st["nearest_hostile"] = {"name": "zombie", "dist": 9.5}
                ex, state = world.session()
                steps = self._run(world, NightShelter(max_wait_s=5), ex, state)
                self.assertIn("shelter_wait", [step["op"] for step in steps])
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(len(state.get_sealed_shelter()["exit_plan"]["seal_cells"]), 9)
                self.assertNotIn("craft", ex.acts)
                self.assertNotIn("interact", ex.acts)
