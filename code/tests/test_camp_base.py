"""Camp chest placement on tree canopies and solid ground."""
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_sprint1_camp_base import CampGridWorld


class CampChestTerrainTests(unittest.TestCase):
    def test_setup_waits_in_canopy_then_places_chest_on_ground(self):
        world = CampGridWorld(
            pos=(0.5, 89.0, 0.5),
            blocks={
                (0, 88, 0): "dark_oak_leaves", (1, 88, 0): "dark_oak_log",
                (0, 79, 0): "grass_block", (1, 79, 0): "grass_block",
            },
            items={"chest": 1},
        )
        ex, state = world.session()

        with self.assertRaisesRegex(EnvBlocked, "身处树冠悬空层") as blocked:
            drive(ManageCampChest(mode="setup"), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "camp_place_spot")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])
        self.assertIsNone(memo_for(state).get_camp())

        world.st["pos"] = [0.5, 80.0, 0.5]
        drive(ManageCampChest(mode="setup"), ex, state)
        self.assertEqual(world.blocks.get((1, 80, 0)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [1, 80, 0])

    def test_setup_on_ground_skips_log_and_leaf_support_candidates(self):
        world = CampGridWorld(
            blocks={
                (0, 63, 0): "grass_block", (1, 63, 0): "dark_oak_log",
                (-1, 63, 0): "dark_oak_leaves", (0, 63, 1): "oak_planks",
            },
            items={"chest": 1},
        )
        ex, state = world.session()

        drive(ManageCampChest(mode="setup"), ex, state)

        self.assertEqual(world.blocks.get((0, 64, 1)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [0, 64, 1])

    def test_setup_rechecks_transient_on_ground_false_over_grass(self):
        world = CampGridWorld(
            pos=(-0.1, 64.0, 0.5),
            blocks={(-1, 63, 0): "grass_block", (-2, 63, 0): "grass_block"},
            items={"chest": 1},
        )
        ex, state = world.session()
        world.st["on_ground"] = False

        def land(_delay):
            world.st["on_ground"] = True

        with patch("mcagent.skills.field.time.sleep", side_effect=land):
            drive(ManageCampChest(mode="setup"), ex, state)

        self.assertEqual(world.blocks.get((-2, 64, 0)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [-2, 64, 0])

    def test_setup_defers_without_chunk_block_when_landing_stays_unconfirmed_over_grass(self):
        for y in (64.0, 65.0, 66.0):
            with self.subTest(y=y):
                world = CampGridWorld(
                    pos=(0.5, y, 0.5),
                    blocks={(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
                    items={"chest": 1},
                )
                ex, state = world.session()
                world.st["on_ground"] = False

                with patch("mcagent.skills.field.time.sleep", return_value=None):
                    with self.assertRaisesRegex(Replan, "建营地箱前站位尚未稳定落地") as deferred:
                        drive(ManageCampChest(mode="setup"), ex, state)
                self.assertNotIsInstance(deferred.exception, EnvBlocked)
                self.assertEqual(ex.acts, [])
                self.assertIsNone(memo_for(state).get_camp())
