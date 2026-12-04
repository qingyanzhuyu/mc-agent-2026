"""Offline regressions for lava egress and a single dispatch through residual fire."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class FireWorld(GridWorld):
    def __init__(self, *, bucket=False, in_lava=False):
        blocks = {(x, 63, z): "stone" for x in range(-3, 4) for z in range(-3, 4)}
        blocks[(0 if in_lava else -1), 64, 0] = "lava"
        super().__init__(blocks=blocks, items={"water_bucket": 1} if bucket else {})
        self.st.update(on_fire=True, in_lava=in_lava, in_water=False, submerged=False)
        self.clock = 100.0
        self.burn_out_at = None
        self.land_at = None

    def status(self, **kw):
        if self.burn_out_at is not None and self.clock >= self.burn_out_at:
            self.st["on_fire"] = False
        if self.land_at is not None and self.clock >= self.land_at:
            self.st["on_ground"] = True
        return super().status(**kw)

    def sleep(self, seconds):
        self.clock += seconds

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": list(pos), "item": item, "in_lava": self.st["in_lava"]}))
        self._need(item)
        self.st.update(on_fire=False, in_water=True)
        return {"changed": True, "target": [0, 64, 0]}

    def control(self, **keys):
        self.calls.append(("control", keys))
        if keys.get("forward"):
            yaw = keys["yaw"]
            x, y, z = self.st["pos"]
            self.st.update(pos=[x - math.sin(yaw), y, z - math.cos(yaw)], in_lava=False)
        return {"moved": 1.0}


class EscapeFireTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def douse(self, world, ex, state):
        with patch("mcagent.skills.escape.time.monotonic", side_effect=lambda: world.clock), \
                patch("mcagent.skills.escape.time.sleep", side_effect=world.sleep):
            skill = EmergencyEscape(intent="douse")
            steps = drive(skill, ex, state)
            self.assertEqual(skill.verify_done(state), "")
        return steps

    def test_water_bucket_is_poured_onto_support_not_used_in_air(self):
        world = FireWorld(bucket=True)
        ex, state = world.session()
        self.douse(world, ex, state)
        self.assertEqual(ex.acts, ["interact"])
        pour, = [args for op, args in world.calls if op == "interact"]
        self.assertIn(pour["pos"], ([0, 63, 0], [0, 64, 0]))
        self.assertEqual(pour["item"], "water_bucket")
        self.assertFalse(state.st["on_fire"])

    def test_residual_fire_retreats_from_lava_once_then_waits_in_same_dispatch(self):
        world = FireWorld()
        world.burn_out_at = 106.0
        ex, state = world.session()
        self.douse(world, ex, state)
        self.assertEqual(ex.acts, ["control"])
        self.assertGreaterEqual(state.pos[0], 1.0)
        self.assertGreaterEqual(world.clock, world.burn_out_at)
        self.assertIsNone(state.get_active_escape())
        self.assertNotEqual(getattr(CampaignPlanner(ledger=()).select(state, []).skill, "name", None),
                            "emergency_escape")

    def test_immersed_with_bucket_jumps_toward_dry_bank_before_pouring(self):
        world = FireWorld(bucket=True, in_lava=True)
        # -X is still lava; Z is walled. +X is the only nearby bank.
        world.blocks[-1, 64, 0] = "lava"
        for z in (-1, 1):
            for y in range(64, 68):
                world.blocks[0, y, z] = "stone"
        press = world.control

        def leave_lava_then_land(**keys):
            receipt = press(**keys)
            world.st["on_ground"] = False
            world.land_at = world.clock + .25
            return receipt

        world.control = leave_lava_then_land
        ex, state = world.session()
        self.douse(world, ex, state)
        self.assertEqual(ex.acts, ["control", "interact"])
        jump = world.calls[0][1]
        self.assertTrue(jump["jump"] and jump["forward"])
        self.assertAlmostEqual(jump["yaw"], -math.pi / 2)
        self.assertFalse(world.calls[1][1]["in_lava"])

    def test_three_recent_lava_stalls_switch_bank_and_log(self):
        for times, switches in (((100, 101, 102, 103), True), ((100, 105, 111, 112), False)):
            with self.subTest(times=times):
                world = FireWorld(in_lava=True)
                ex, state = world.session()
                requests = []
                world.control = lambda **kw: requests.append(kw) or {"moved": 0.0}
                with patch("mcagent.skills.escape.time.monotonic", side_effect=lambda: world.clock), \
                        patch.object(ex, "log") as log:
                    for t in times:
                        world.clock = t
                        with self.assertRaisesRegex(Replan, "岩浆中"):
                            drive(EmergencyEscape(intent="douse"), ex, state)
                self.assertEqual(len(requests), 4)
                self.assertTrue(all(req.get("jump") for req in requests))
                self.assertEqual(len({req.get("yaw") for req in requests[:3]}), 1)
                self.assertEqual(requests[3].get("yaw") != requests[0].get("yaw"), switches)
                if switches:
                    self.assertIn("10 秒内三次", log.call_args.args[0])
                else:
                    log.assert_not_called()

    def test_waiting_is_bounded_and_does_not_claim_extinguishment(self):
        world = FireWorld()
        ex, state = world.session()
        with patch("mcagent.skills.escape.time.monotonic", side_effect=lambda: world.clock), \
                patch("mcagent.skills.escape.time.sleep", side_effect=world.sleep):
            with self.assertRaisesRegex(Replan, "仍处于着火"):
                drive(EmergencyEscape(intent="douse"), ex, state)
        self.assertTrue(state.st["on_fire"])
        self.assertEqual(ex.acts, ["control"])
        self.assertIsNone(state.get_active_escape())
