"""Woodless opening: travel and observe before retrying wood, but never at night."""
import math
import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import GatherWood, reset_world_memo
from mcagent.runtime import EnvBlocked
from mcagent.skills.declutter import select_junk
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class _WoodlessPlain(RichGridWorld):
    log = (95, 64, 0)
    spare = (96, 64, 4)

    def __init__(self, *, day=True, items=None):
        super().__init__(blocks={(x, 63, z): "grass_block" for x in range(-4, 106) for z in range(-4, 5)},
                         items=items)
        self.blocks[self.spare] = "birch_log"
        self.st.update(is_day=day, time_of_day=3000 if day else 16000, dimension="overworld",
                       in_water=False, submerged=False)
        self.blocks[self.log] = "oak_log"
        self.wood_scans = []

    def find_blocks(self, types=None, radius=16, **kwargs):
        if types and "oak_log" in types:
            self.wood_scans.append((tuple(self.st["pos"]), radius))
            result = super().find_blocks(types=types, radius=radius, **kwargs)
            # The far trees aren't in loaded chunks until the expedition moves.
            if self.st["pos"][0] < 60:
                result["blocks"] = [row for row in result["blocks"] if row["pos"][0] < 60]
            return result
        return super().find_blocks(types=types, radius=radius, **kwargs)


class WoodSearchTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_scout_moves_one_direction_and_resumes_harvesting_a_newly_seen_tree(self):
        world = _WoodlessPlain()
        ex, state = world.session()
        steps = drive(GatherWood(count=1), ex, state)

        scouting = [step for step in steps if step.get("reason") == "wood_search"]
        self.assertTrue(scouting)
        landings = [step["result"]["pos"] for step in scouting]
        self.assertTrue(all(a[0] < b[0] for a, b in zip([[0.5, 64, 0.5], *landings], landings)))
        self.assertTrue(all(abs(p[2] - 0.5) <= 1 for p in landings))
        self.assertGreaterEqual(math.dist(landings[-1], (0.5, 64, 0.5)), 48)
        self.assertLessEqual(math.dist(landings[-1], (0.5, 64, 0.5)), 96)
        self.assertEqual(len(world.wood_scans), len(set(world.wood_scans)))
        self.assertEqual(state.count("oak_log"), 1)
        self.assertTrue(any(entry.pos == world.spare for entry in memo_for(state).query("wood")))

    def test_no_night_expedition_then_daylight_releases_wood(self):
        for short in (False, True):
            with self.subTest(short=short):
                world = _WoodlessPlain(day=False)
                ex, state = world.session()
                wood = GatherWood(count=1, night_start=short)
                with self.assertRaises(EnvBlocked) as caught:
                    drive(wood, ex, state)
                self.assertEqual(caught.exception.wake_on, "day")
                self.assertEqual(ex.acts, [])
                rules = RulePlanner()
                rules.record_environment_block(wood, caught.exception, state)
                self.assertIn(rules.choose(state).skill.name, {"night_shelter", "enter_spawn_shelter"})

                world.st.update(is_day=True, time_of_day=3000)
                state.set_status(world.status())
                rules.refresh_environment_blocks(state)
                self.assertIsNone(rules.environment_block(GatherWood.goal))
                drive(GatherWood(count=1), ex, state)
                self.assertEqual(state.count("oak_log"), 1)

    def test_night_does_not_follow_a_distant_wood_lead(self):
        distant = (40, 64, 0)
        world = _WoodlessPlain(day=False)
        world.blocks[distant] = "birch_log"
        ex, state = world.session()
        memo_for(state).record_seen("wood", "birch_log", distant)

        with self.assertRaises(EnvBlocked) as caught:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(caught.exception.wake_on, "day")
        self.assertEqual(ex.acts, [])

    def test_dusk_during_outbound_hop_cancels_the_rest_of_the_search(self):
        world = _WoodlessPlain()
        move_to = world.move_to

        def land_at_dusk(*args, **kwargs):
            result = move_to(*args, **kwargs)
            world.st.update(is_day=False, time_of_day=13000)
            return result

        world.move_to = land_at_dusk
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(caught.exception.wake_on, "day")
        self.assertEqual(ex.acts, ["move_to"])

    def test_cooling_nearby_tree_does_not_prevent_search_for_other_trees(self):
        cooled = (0, 64, 2)
        world = _WoodlessPlain()
        world.blocks[cooled] = "oak_log"
        ex, state = world.session()
        voxel_cache_for(state).mark_unreachable("gather_wood", cooled, dimension="overworld")
        steps = drive(GatherWood(count=1), ex, state)

        self.assertGreaterEqual(state.pos[0], 60)
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(world.blocks[cooled], "oak_log")
        self.assertEqual(steps[0]["op"], "move_to")

    def test_sapling_is_planted_on_nearby_soil_not_tossed(self):
        world = _WoodlessPlain(items={"oak_sapling": 6})
        ex, state = world.session()
        self.assertFalse(any(item == "oak_sapling" for item, _ in select_junk(state, aggressive=True)))

        drive(GatherWood(count=1), ex, state)

        planted = [cell for cell, name in world.blocks.items() if name == "oak_sapling"]
        self.assertEqual(len(planted), 1)
        x, y, z = planted[0]
        self.assertLessEqual(math.dist((x, y, z), (0, 64, 0)), 2)
        self.assertEqual(world.blocks[x, y - 1, z], "grass_block")
        self.assertIn(planted[0], memo_for(state).landmarks("planted_sapling"))
        self.assertEqual(state.count("oak_sapling"), 5)
        self.assertNotIn("toss", ex.acts)
