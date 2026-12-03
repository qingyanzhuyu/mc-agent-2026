"""Replay the 84.5–85.0 shelter entry oscillation through skill and dispatch."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills import base as skill_base
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from tests.test_night_shelter_entry import StairLipWorld, through_first_placement


class WideLipWorld(StairLipWorld):
    def __init__(self, **kwargs):
        super().__init__((85.0, 84.9, 84.8, 84.9, 85.0, 84.5) * 3, **kwargs)

    def status(self, timeout=10):
        vy = {84.5: -4.611, 84.8: -3.105, 84.9: -1.568}.get(self.ys[0]) if self.ys else None
        self.st.update(velocity=None if vy is None else [0, vy, 0], speed=0)
        return super().status(timeout)


class OrdinaryAirborneShelterTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(skill_base, "_COOLDOWN", {}))
        self.enterContext(patch("mcagent.skills.night_shelter.time.sleep"))

    def _blocked(self, world, planner):
        ex, state = world.session()
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, NightShelter)
        with self.assertRaises(EnvBlocked) as failure:
            drive(skill, ex, state)
        planner.record_environment_block(skill, failure.exception, state)
        return ex, state, failure.exception

    def test_wide_oscillation_checks_adjacent_lower_dry_tread_before_first_edit(self):
        world = WideLipWorld()
        world.st["pos"][0] = 0.5
        ex, state = world.session()
        steps = drive(through_first_placement(NightShelter(), ex, state), ex)
        self.assertEqual([step["pos"] for step in steps if step["op"] == "shelter_landing"], [[-1, 84, 0]])
        self.assertEqual(ex.acts.count("control"), 1)
        self.assertNotIn("move_to", ex.acts)
        pos, grounded, reread = world.dig_stances[0]
        self.assertLess(pos[0], 0)
        self.assertTrue(grounded and reread)

    def test_one_attempt_and_no_edits_until_first_real_grounded_status(self):
        world = WideLipWorld(landing="stalled")
        planner = CampaignPlanner(strategy="rule", min_verified="offline")
        ex, state, blocked = self._blocked(world, planner)
        self.assertEqual(ex.acts, ["control"])
        self.assertEqual(blocked.wake_on, "night_shelter_landing")
        for y, grounded, ready, alive in (
            (85.0, False, True, True), (84.5, False, True, True), (83.6, False, True, True),
            (84.0, True, False, True),
        ):
            state.set_status({**state.snapshot(), "pos": [0.4, y, 0.5], "on_ground": grounded,
                              "ready": ready, "alive": alive})
            self.assertIsNone(planner.select(state, []).skill)
            self.assertIs(planner.rules.environment_block(NightShelter.goal), blocked)
        world.st.update(pos=[0.4, 83.0, 0.5], on_ground=True)
        state.refresh_status(world, max_age_s=0)
        landing = planner.select(state, []).skill
        self.assertIsInstance(landing, NightShelter)
        self.assertFalse(landing.step(ex, state))
        self.addCleanup(landing.abort)
        self.assertEqual((landing.last["op"], landing.last["pos"]), ("shelter_landing", [0, 83, 0]))
        self.assertEqual(ex.acts, ["control"])

    def test_unverified_route_holds_in_focus_until_clear_horizontal_change(self):
        world = WideLipWorld()
        del world.blocks[-2, 83, 0]
        world.st["pos"][0] = -0.95
        planner = CampaignPlanner(mode="focus", focus_skill="night_shelter", min_verified="offline")
        ex, state, blocked = self._blocked(world, planner)
        self.assertEqual(ex.acts, [])
        for x, y in ((-1.05, 84.5), (-0.97, 85.0), (-1.19, 85.0), (-0.01, 84.5), (0.19, 84.5)):
            state.set_status({**state.snapshot(), "pos": [x, y, 0.5]})
            self.assertIsNone(planner.select(state, []).skill)
        self.assertIs(planner.rules.environment_block(NightShelter.goal), blocked)
        state.set_status({**state.snapshot(), "pos": [-1.25, 84.5, 0.5]})
        self.assertIsInstance(planner.select(state, []).skill, NightShelter)

    def test_focus_mine_exit_can_proceed_on_first_landing(self):
        world = WideLipWorld(landing="stalled")
        planner = CampaignPlanner(mode="focus", focus_skill="night_shelter", min_verified="offline")
        _, state, _ = self._blocked(world, planner)
        world.st.update(pos=[0.4, 83.0, 0.5], on_ground=True)
        state.refresh_status(world, max_age_s=0)
        remember_underground(state)
        self.assertEqual(planner.select(state, []).skill.name, "return_to_surface")
        self.assertIsNone(planner.rules.environment_block(NightShelter.goal))

    def test_same_position_releases_when_world_generation_changes(self):
        world = WideLipWorld(support=False)
        planner = CampaignPlanner(strategy="legacy", min_verified="offline")
        ex, state, _ = self._blocked(world, planner)
        old = state.snapshot()
        state.set_status({**old, "dimension": "the_nether"})
        state.set_status(old)
        self.assertIsInstance(planner.select(state, []).skill, NightShelter)
        self.assertEqual(ex.acts, [])

    def test_true_fall_with_horizontal_drift_does_not_dispatch_food_or_work(self):
        world = StairLipWorld((87.0, 86.8, 86.6, 86.4, 86.2, 86.0, 85.8, 85.6))
        world.items["bread"] = 3
        planner = CampaignPlanner(strategy="rule", min_verified="offline")
        ex, state, blocked = self._blocked(world, planner)
        self.assertIsNone(blocked.column)
        state.set_status({**state.snapshot(), "pos": [-2.5, 83.7, 0.5], "food": 10})
        self.assertIsNone(planner.select(state, []).skill)
        state.set_status({**state.snapshot(), "in_lava": True})
        escape = planner.select(state, [])
        self.assertTrue(escape.safety_escape)
        self.assertEqual(escape.skill.name, "emergency_escape")
        self.assertEqual(ex.acts, [])

    def test_airborne_water_and_fire_preempt_focused_work(self):
        for flag, intent in (("in_water", "surface"), ("on_fire", "douse")):
            with self.subTest(flag=flag):
                world = WideLipWorld()
                ex, state = world.session()
                world.st.update({flag: True, "food": 10})
                with self.assertRaises(EnvBlocked):
                    drive(NightShelter(), ex, state)
                self.assertEqual(ex.acts, [])
                planner = CampaignPlanner(mode="focus", focus_skill="eat_food", min_verified="offline")
                decision = planner.select(state, [])
                self.assertTrue(decision.safety_escape)
                self.assertEqual(decision.skill.name, "emergency_escape")
                self.assertEqual(decision.skill.args["intent"], intent)
