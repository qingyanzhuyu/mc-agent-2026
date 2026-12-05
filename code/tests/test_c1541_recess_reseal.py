"""C-1541: reclaimed station niches must not leave the sealed shelter open."""
import unittest
from unittest.mock import patch

from mcagent.runtime import Replan
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.workstations import temp_station


def _sealed(state, *, kind="dig2_anchor_fill1", cap=(0, 66, 0), **extra):
    state.set_sealed_shelter({
        "pos": [0.5, 64.0, 0.5], "dim": "overworld", "kind": kind, "cap": cap,
        "exit_plan": {"seal_cells": (cap,)}, **extra,
    })


class RecessWorld(GridWorld):
    """A 2-high pit with one wall cell that can be carved for a temporary station."""

    def __init__(self, *, open_faces=(), items=None):
        blocks = {
            (0, 63, 0): "stone",        # stance floor
            (1, 65, 0): "grass_block",  # carved station cell
            (1, 64, 0): "bedrock",      # support / anchor under the niche
            (1, 66, 0): "stone",        # niche roof
            (2, 65, 0): "stone",        # niche far wall
            (1, 65, 1): "stone",
            (1, 65, -1): "stone",
        }
        for cell in open_faces:
            blocks.pop(cell, None)
        super().__init__(blocks=blocks, items={"crafting_table": 1, "cobblestone": 8, **(items or {})})

    def find_blocks(self, types=None, radius=6, limit=24):
        return {"blocks": []}


class RecessBackfillTests(unittest.TestCase):
    target = (1, 65, 0)

    def run_station(self, world):
        ex, state = world.session()
        _sealed(state)
        worked = []

        def work(cell):
            worked.append(tuple(cell))
            self.assertEqual(world.blocks[tuple(cell)], "crafting_table")
            yield from ()

        drive(temp_station(ex, state, state.snapshot(), "crafting_table", work=work,
                           available=lambda cell: cell == self.target), ex)
        self.assertEqual(worked, [self.target])
        return world, state

    def test_open_carved_niche_is_backfilled_after_reclaim(self):
        world, state = self.run_station(RecessWorld(open_faces=((1, 66, 0),)))
        self.assertEqual(world.blocks[self.target], "cobblestone")
        self.assertEqual([op for op, _ in world.calls], ["dig", "place", "dig", "place"])
        self.assertEqual(world.calls[-1][1]["item"], "cobblestone")
        self.assertFalse(state.get_sealed_shelter().get("wall_gap"))

    def test_enclosed_carved_niche_stays_open_for_reuse(self):
        world, state = self.run_station(RecessWorld())
        self.assertNotIn(self.target, world.blocks)
        self.assertEqual([op for op, _ in world.calls], ["dig", "place", "dig"])
        self.assertFalse(state.get_sealed_shelter().get("wall_gap"))

    def test_backfill_without_material_marks_the_wall_unsealed(self):
        world = RecessWorld(open_faces=((1, 66, 0),), items={"cobblestone": 0})
        del world.items["cobblestone"]
        ex, state = world.session()
        _sealed(state)

        def work(_):
            yield from ()

        drive(temp_station(ex, state, state.snapshot(), "crafting_table", work=work,
                           available=lambda cell: cell == self.target), ex)
        info = state.get_sealed_shelter()
        self.assertEqual(info["wall_gap"], list(self.target))
        self.assertTrue(info["seal_unverified"])


class HostileWaitWorld(GridWorld):
    def __init__(self, mobs, *, blocks=None):
        super().__init__(blocks=blocks or {(0, 63, 0): "stone"}, items={})
        self.mobs = list(mobs)

    def get_entities(self, radius=8, types=None):
        return {"entities": [dict(mob) for mob in self.mobs]}


class ShelterWaitBreachTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.sleeps = []
        for name, fake in (("monotonic", lambda: self.now), ("sleep", self.sleep)):
            clock = patch(f"mcagent.skills.night_shelter.time.{name}", fake)
            clock.start()
            self.addCleanup(clock.stop)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def wait(self, world):
        ex, state = world.session()
        world.st.update(time_of_day=18000, is_day=False)
        state.set_status(world.status())
        _sealed(state, kind="dig3_fill1")
        skill = NightShelter(max_wait_s=3, poll_interval_s=0.2)
        self.now += 2.0
        return ex, state, skill

    def test_attack_damage_aborts_the_plain_wait_and_marks_unsealed(self):
        ex, state, skill = self.wait(HostileWaitWorld([]))
        state.last_hurt_at = self.now
        state.last_hurt_info = {"source": "mob_attack", "damage": 1.0}
        with self.assertRaisesRegex(Replan, "不封闭"):
            drive(skill._wait_inside(ex, state), ex, state, max_steps=4)
        self.assertIsNone(state.get_sealed_shelter())

    def test_unblocked_close_hostile_aborts_wait(self):
        ex, state, skill = self.wait(HostileWaitWorld([
            {"id": 7, "type": "hostile", "name": "spider", "pos": [0.5, 64.0, 1.6]},
        ]))
        ex.client.st["nearest_hostile"] = {"id": 7, "name": "spider", "dist": 1.6}
        with self.assertRaisesRegex(Replan, "spider"):
            drive(skill._wait_inside(ex, state), ex, state, max_steps=4)
        self.assertIsNone(state.get_sealed_shelter())

    def test_hostile_behind_a_solid_wall_keeps_waiting(self):
        world = HostileWaitWorld([
            {"id": 7, "type": "hostile", "name": "spider", "pos": [0.5, 64.0, 2.4]},
        ], blocks={(0, 63, 0): "stone", (0, 64, 1): "stone", (0, 65, 1): "stone"})
        ex, state, skill = self.wait(world)
        world.st["nearest_hostile"] = {"id": 7, "name": "spider", "dist": 1.9}
        steps = drive(skill._wait_inside(ex, state), ex, state, max_steps=40)
        self.assertTrue(any(step["op"] == "shelter_wait" for step in steps))
        self.assertIsNotNone(state.get_sealed_shelter())

    def test_marked_wall_gap_aborts_before_any_idle(self):
        ex, state, skill = self.wait(HostileWaitWorld([]))
        info = state.get_sealed_shelter()
        state.set_sealed_shelter({**info, "wall_gap": [1, 65, 0], "seal_unverified": True})
        with self.assertRaisesRegex(Replan, "未回填"):
            drive(skill._wait_inside(ex, state), ex, state, max_steps=3)
        self.assertIsNone(state.get_sealed_shelter())


if __name__ == "__main__":
    unittest.main()
