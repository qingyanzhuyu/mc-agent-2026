"""Open-ocean emergency escape: actual rescues and dispatch across bobbing."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.testing import drive

from test_escape_water import EscapeWorld


class OpenOceanWorld(EscapeWorld):
    def __init__(self, *, items=None, daytime=False):
        super().__init__(pos=(0.5, 62.2, 0.5), items=items, in_water=True)
        self.st.update(is_day=daytime, on_ground=False, oxygen=20)
        self.mount_succeeds = True
        self.boat = None

    def get_block(self, pos, *, use_cache=True):
        if tuple(pos) not in self.blocks and pos[1] <= 62:
            return {"name": "water", "properties": {"level": "0"}}
        return super().get_block(pos, use_cache=use_cache)

    def get_entities(self, radius=32, types=None):
        return {"entities": [self.boat] if self.boat else []}

    def use_item(self, item, target=None, **kwargs):
        receipt = super().use_item(item, target, **kwargs)
        self.items[item] -= 1
        x, y, z = target["pos"]
        self.boat = {"id": 23, "name": item, "pos": [x + .5, y + .875, z + .5]}
        return {**receipt, "entity": self.boat}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if self.mount_succeeds and entity_id == self.boat["id"]:
            self.st.update(in_vehicle={"id": entity_id, "name": self.boat["name"]})
        return {"entity": self.boat}


class OpenWaterEmergencyEscapeTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        for patched in (patch.dict(_COOLDOWN, clear=True),
                        patch("time.monotonic", lambda: self.now), patch("time.time", lambda: self.now)):
            patched.start()
            self.addCleanup(patched.stop)

    def session(self, world):
        ex, state = world.session()
        planner = CampaignPlanner(ledger=(), read_block=world.get_block, clock=lambda: self.now)
        return ex, state, planner

    def surface(self, planner, state):
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.name, "emergency_escape")
        self.assertEqual(decision.skill.args, {"intent": "surface"})
        return decision.skill

    def test_two_shore_misses_survive_drift_and_resurfacing(self):
        for daytime in (False, True):
            with self.subTest(daytime=daytime):
                world = OpenOceanWorld(daytime=daytime)
                if daytime:
                    world.st["nearest_hostile"] = {"name": "drowned", "dist": 17}
                ex, state, planner = self.session(world)
                for x in (0.5, 2.5):
                    world.st["pos"] = [x, 62.2, 0.5]
                    state.set_status(world.status())
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(self.surface(planner, state), ex, state)
                    last_miss = self.now
                    self.now += 2
                self.assertEqual(ex.acts, [])  # No untargeted swimming from the surface.

                for x in (3.5, 4.5, 5.5):
                    self.now += 1
                    world.st["pos"] = [x, 62.2, 0.5]
                    state.set_status(world.status())
                    decision = planner.select(state, [])
                    self.assertIsNone(decision.skill)
                    self.assertTrue(decision.safety_escape)

                world.st.update(pos=[5.5, 61.0, 0.5], submerged=True, oxygen=5)
                state.set_status(world.status())
                world.on_control = lambda _: world.st.update(pos=[5.5, 62.2, 0.5], submerged=False)
                drive(self.surface(planner, state), ex, state)
                pulses = [keys for keys in world.control_requests if keys.get("jump")]
                self.assertEqual(len(pulses), 1)
                self.assertFalse(any(keys.get("forward") for keys in world.control_requests))
                self.assertIsNone(planner.select(state, []).skill)

                # Continued misses release only one recheck at a time. Move
                # cells at each retry so the legacy same-cell budget cannot mask a regression.
                for i, backoff in enumerate((60, 120, 240, 300, 300, 300, 300)):
                    world.st["pos"] = [6.5 + i % 2, 62.2, 0.5]
                    state.set_status(world.status())
                    self.now = last_miss + backoff - 0.25
                    self.assertIsNone(planner.select(state, []).skill)
                    self.now += 0.25
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(self.surface(planner, state), ex, state)
                    last_miss = self.now

    def test_shallow_step_precedes_blind_swimming(self):
        world = OpenOceanWorld(items={"cobblestone": 1})
        world.blocks[(1, 61, 0)] = "stone"
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state, planner = self.session(world)
        drive(self.surface(planner, state), ex, state)
        self.assertEqual(ex.acts[0], "place")
        self.assertEqual(world.blocks[(1, 62, 0)], "cobblestone")
        self.assertFalse(state.st["in_water"])

    def test_boat_is_deployed_and_boarded_instead_of_swimming(self):
        for mounted in (True, False):
            with self.subTest(mounted=mounted):
                world = OpenOceanWorld(items={"oak_boat": 1})
                world.mount_succeeds = mounted
                ex, state, planner = self.session(world)
                skill = self.surface(planner, state)
                if mounted:
                    drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")
                    decision = planner.rules.choose_urgent_survival_or_safe_mode(state)
                    self.assertIsNone(decision.skill if decision else None)
                else:
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(skill, ex, state)
                self.assertEqual(ex.acts, ["use_item", "interact"])
