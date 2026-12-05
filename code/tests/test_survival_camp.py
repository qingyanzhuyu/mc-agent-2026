"""Night bed preparation safety regressions."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.base import failure
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_camp import SleepInBed
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for


class SleepCraftSafetyTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("mcagent.skills.survival_camp.monotonic", return_value=100.0))

    def world(self, *, armor=0, hostile=None, table=(-2, 84, 0), nearby_beds=(), **items):
        floor = {(x, 83, z): "stone" for x in range(-4, 11) for z in range(-4, 5)}
        floor[table] = "crafting_table"
        world = ScriptedWorld(pos=(0.5, 84, 0.5), blocks=floor,
                              items={"white_wool": 3, "oak_planks": 3, **items})
        world.st.update(dimension="overworld", is_day=False, time_of_day=15000, armor_points=armor)
        if hostile is not None:
            world.st["nearest_hostile"] = {"name": "zombie", "dist": hostile}
        world.queue("advancements", {"completed": []})
        world.queue("find_blocks", {"blocks": [
            {"name": "white_bed", "pos": list(pos)} for pos in nearby_beds
        ]})
        return world

    def test_exposed_unarmored_sleep_yields_to_shelter_and_skips_table_lookup(self):
        world = self.world(hostile=20, stone_pickaxe=1, cobblestone=64)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", (-2, 84, 0), dimension="overworld")

        decision = RulePlanner().choose(state)
        self.assertEqual(decision.skill.name, "build_spawn_shelter")
        with self.assertRaises(Replan):
            drive(SleepInBed(), ex, state)  # Bypass dispatch to exercise the independent execution guard.
        self.assertEqual(ex.acts, [])

    def test_unarmored_open_air_and_armored_near_hostile_each_block_crafting(self):
        # C-1561：合床只拦 8 格内同层敌怪；24 格外的敌情不再阻止原地合床。
        for armor, hostile in ((0, None), (6, 5)):
            with self.subTest(armor=armor, hostile=hostile):
                world = self.world(armor=armor, hostile=hostile)
                ex, state = world.session()
                self.assertTrue(SleepInBed.blocked(state))
                with self.assertRaises(Replan):
                    drive(SleepInBed(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_nearby_existing_bed_still_usable_without_armor(self):
        bed = (2, 84, 0)
        world = self.world(nearby_beds=(bed,))
        world.blocks[bed] = world.blocks[(3, 84, 0)] = "white_bed"
        world.queue("advancements", {"completed": []})

        def sleep(world, **_):
            world.st["is_sleeping"] = True
            return {"slept": True}

        world.queue("interact", sleep)
        ex, state = world.session()
        memo_for(state).record_station("white_bed", bed, dimension="overworld")
        self.assertEqual(SleepInBed.blocked(state), "")
        drive(SleepInBed(), ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertTrue(state.snapshot()["is_sleeping"])

    def test_unarmored_stale_shelter_seal_does_not_allow_table_work(self):
        world = self.world()
        ex, state = world.session()
        state.set_sealed_shelter({"dim": "overworld", "pos": [0, 84, 0], "cap": [0, 86, 0]})
        self.assertEqual(SleepInBed.blocked(state), "")
        with self.assertRaisesRegex(Replan, "未确认封口完好"):
            drive(SleepInBed(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_hostile_approaching_during_table_walk_prevents_craft(self):
        table = (7, 84, 0)
        world = self.world(armor=6, table=table)
        world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": list(table)}]})

        def arrive(world, **_):
            # C-1561：只有 8 格内同层的敌怪才中止原地合床。
            world.st.update(pos=[5.5, 84.0, 0.5], nearest_hostile={"name": "zombie", "dist": 5.0})
            return {"pos": world.st["pos"]}

        world.queue("move_to", arrive)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(SleepInBed(), ex, state)
        self.assertEqual(ex.acts, ["move_to"])

    def test_hurt_during_craft_defers_retry_even_after_hostile_leaves(self):
        for reply in (ApiError("interrupted", "Action craft interrupted by hurt", {"cause": "hurt"}),
                      {"interrupted_by": "hurt", "gained": 0}):
            with self.subTest(reply=reply):
                self.clock.return_value = 100.0
                world = self.world(armor=6)
                world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": [-2, 84, 0]}]})
                world.queue("craft", reply)
                ex, state = world.session()
                with self.assertRaises((Replan, ApiError)) as stopped:
                    drive(SleepInBed(), ex, state)
                code, details = failure(stopped.exception)
                self.assertEqual((code, details.get("cause", details.get("interrupted_by"))), ("interrupted", "hurt"))
                self.assertEqual(ex.acts, ["craft"])

                world.queue("advancements", {"completed": []})
                world.queue("find_blocks", {"blocks": []})
                self.clock.return_value = 129.0
                self.assertTrue(SleepInBed.blocked(state))
                with self.assertRaises(Replan):
                    drive(SleepInBed(), ex, state)
                self.assertEqual(ex.acts, ["craft"])
                self.clock.return_value = 130.0
                self.assertEqual(SleepInBed.blocked(state), "")
