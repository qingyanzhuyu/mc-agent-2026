"""C-1568: daylight food-cover exit and next-dispatch regression for hs6_38605."""
import math
import time
import unittest
from unittest.mock import patch

from mcagent.loop.hunger_guard import choose_hunger_guard
from mcagent.loop.policy import RulePlanner
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.night_shelter import NightShelter, recent_hungry_pit_exit
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import drive
from test_night_respawn_bury import CAP, RespawnWorld, shaft


class DayFoodCoverPitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        self.now = time.monotonic()
        self.enterContext(patch("mcagent.skills.night_shelter.time.monotonic", lambda: self.now))
        self.enterContext(patch("mcagent.skills.night_shelter.time.sleep", self.advance))
        self.world = RespawnWorld(blocks={**shaft(support=True), (0, 64, 2): "grass_block"})
        self.world.set_dawn(8000)
        self.world.st.update(health=6, food=14)
        self.ex, self.state = self.world.session()
        drive(NightShelter.for_food_cover(), self.ex, self.state)
        self.assertEqual(self.world.blocks[CAP], "dirt")
        self.assertTrue(self.state.get_sealed_shelter()["food_cover"])

    def advance(self, seconds):
        self.now += seconds

    def spider(self, pos):
        mob = {"id": 1, "name": "spider", "pos": pos, "dist": math.dist(self.world.st["pos"], pos)}
        self.world.hostiles = [mob]
        self.world.st["nearest_hostile"] = {k: mob[k] for k in ("id", "name", "dist")}
        self.state.set_status(self.world.status())

    def wait(self):
        skill = NightShelter(max_wait_s=30, poll_interval_s=5)
        return drive(skill, self.ex, self.state, max_steps=20)

    def assert_surfaced(self):
        self.assertEqual(self.state.pos, [0.5, 64.0, 0.5])
        self.assertIsNone(self.state.get_sealed_shelter())

    def test_day_pit_opens_when_rock_shields_the_uncapped_exit(self):
        self.spider([0.5, 60.0, 6.5])

        steps = self.wait()

        self.assert_surfaced()
        self.assertNotIn("shelter_wait", [step["op"] for step in steps])
        self.assertTrue(recent_hungry_pit_exit(self.state))

    def test_day_pit_keeps_cap_for_visible_mobs_at_six_and_ten_blocks(self):
        for distance in (6, 10):
            with self.subTest(distance=distance):
                self.spider([distance + 0.5, 62.0, 0.5])

                steps = self.wait()

                self.assertEqual([step["op"] for step in steps], ["shelter_wait"] * 6)
                self.assertEqual(self.world.blocks[CAP], "dirt")
                self.assertTrue(self.state.is_in_sealed_shelter())
                self.assertFalse(recent_hungry_pit_exit(self.state))

    def test_already_clear_day_pit_exits_without_setting_hunger_handoff(self):
        self.spider([11.5, 50.0, 0.5])  # Outside the food-cover ring even at the pit floor.

        self.wait()

        self.assert_surfaced()
        self.assertFalse(recent_hungry_pit_exit(self.state))

    def test_surfacing_across_sixteen_block_boundary_does_not_redispatch_food_cover(self):
        pos = [11.5, 52.0, 0.5]  # 14.9 m from the pit floor; 16.3 m from the surface.
        self.spider(pos)
        self.wait()
        self.assert_surfaced()
        self.assertTrue(recent_hungry_pit_exit(self.state))
        self.spider(pos)
        rules = RulePlanner(clock=lambda: self.now, station_client=self.world)
        _COOLDOWN[GatherFood.goal] = time.time() + 600
        rules._food_search.scout_retry = ("overworld", self.now + 60)
        rules._food_search.survey_retry = ("overworld", self.now + 60)

        decision = choose_hunger_guard(rules, self.state)

        self.assertIsNone(decision, getattr(decision, "reason", ""))
