"""Emergency escape intent gates and completion from a dry start."""
import unittest

from mcagent.runtime import Replan
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class EmergencyEscapeIntentTests(unittest.TestCase):
    def test_creeper_on_dry_ground_allows_flee_not_surface(self):
        world = GridWorld()
        world.st.update(in_water=False, submerged=False, on_ground=True,
                        nearest_hostile={"id": 7, "name": "creeper", "dist": 9.0})
        _, state = world.session()

        self.assertFalse(EmergencyEscape(intent="surface").can_start(state))
        self.assertTrue(EmergencyEscape(intent="flee").can_start(state))

    def test_either_water_flag_allows_surface_but_not_flee_on_ground(self):
        world = GridWorld()
        surface = EmergencyEscape(intent="surface")
        flee = EmergencyEscape(intent="flee")
        _, state = world.session()
        for wet, submerged in ((True, False), (False, True)):
            with self.subTest(in_water=wet, submerged=submerged):
                state.set_status({**world.status(), "in_water": wet, "submerged": submerged})
                self.assertTrue(surface.can_start(state))
                self.assertFalse(flee.can_start(state))

    def test_flee_requires_hostile_or_landing_risk(self):
        world = GridWorld()
        _, state = world.session()
        flee = EmergencyEscape(intent="flee")
        state.set_safety_intent({"kind": "flee"})
        self.assertFalse(flee.can_start(state))

        state.set_safety_intent(None)
        for status in ({"on_ground": False}, {"in_air": True}):
            with self.subTest(status=status):
                state.set_status({**world.status(), **status})
                self.assertEqual(EmergencyEscape.blocked(state), "")
                self.assertTrue(flee.can_start(state))

        state.set_status(world.status())
        state.set_safety_intent({"kind": "void_risk"})
        self.assertTrue(flee.can_start(state))

    def test_dispatch_that_reaches_surface_from_dry_ground_replans(self):
        world = GridWorld(blocks={(0, 63, 0): "stone"})
        world.st.update(in_water=False, submerged=False, on_ground=True,
                        nearest_hostile={"id": 7, "name": "creeper", "dist": 9.0})
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        # A confirmed rule dispatch or a state change after admission can bypass can_start.
        with self.assertRaisesRegex(Replan, "起始未在水中"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])


if __name__ == "__main__":
    unittest.main()
