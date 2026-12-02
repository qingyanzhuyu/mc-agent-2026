"""Replay contact-fire events with a false /status.on_fire (API §3.1, §3.6)."""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop, RulePlanner
from mcagent.loop.policy import PlanDecision, _extract_escape_intent, _is_urgent_escape_hazard
from mcagent.runtime import Replan, Safety, State
from mcagent.skills.base import Skill, rec
from mcagent.skills.field import _standable_cell
from mcagent.skills.nav import NavRouteBlocked, move_segmented
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import CountingExecutor, GridWorld, drive


class _FireWorld(GridWorld):
    def __init__(self, *, fire="fire", sides=()):
        super().__init__(blocks={(0, 64, 0): fire, (0, 63, 0): "gravel",
                                 **{(x, 63, z): "stone" for x, z in sides}})
        self.st.update(on_fire=False, in_lava=False, dimension="overworld", health=8, food=7)
        self.motion = 1.0
        self.events_log = []

    def events(self, since=0, limit=100):
        events = [ev for ev in self.events_log if ev["seq"] > since][:limit]
        return {"events": events, "last_seq": events[-1]["seq"] if events else since}

    def hurt(self, source="in_fire", *, age=0):
        self.events_log.append({"type": "hurt", "seq": len(self.events_log) + 1,
                                "t": int((time.time() - age) * 1000), "source": source,
                                "likely_attacker": {"name": "skeleton", "dist": 10}})

    def control(self, *, yaw, **keys):
        self.calls.append(("control", {"yaw": yaw, **keys}))
        if keys.get("forward"):
            self.st["pos"][0] -= math.sin(yaw) * self.motion
            self.st["pos"][2] -= math.cos(yaw) * self.motion
        return {"pos": list(self.st["pos"])}

    def advancements(self, **kwargs):
        return {"advancements": []}

    def wait_ready(self, **kwargs):
        return self.status()


class _GatherWood(Skill):
    name = "gather_wood"
    goal = "test:gather_wood"

    def run(self, ex, state):
        pos = [4.5, 64.0, 0.5]
        yield rec("move_to", ex.move_to(pos=pos))


class ContactFireTests(unittest.TestCase):
    def test_contact_preempts_food_and_leaves_with_one_guarded_press(self):
        world = _FireWorld(sides=((1, 0),))
        world.items["bread"] = 2
        ex, state = world.session()
        state.drain(world)
        world.hurt()
        world.hurt("on_fire")  # A later burning tick must not hide the contact tick.
        state.drain(world)
        hazards = Safety().hazards(state)
        self.assertEqual((hazards[0]["kind"], hazards[0]["severity"]), ("douse", "urgent"))
        self.assertNotIn("flee", [hazard["kind"] for hazard in hazards])
        self.assertTrue(_is_urgent_escape_hazard(state))
        self.assertEqual(_extract_escape_intent(state, physical_only=True)[0], "douse")
        planner = RulePlanner(min_verified="offline")
        decision = planner.choose_urgent_survival_or_safe_mode(state)
        self.assertEqual(decision.skill.args, {"intent": "douse"})
        state.set_safety_intent(hazards[0])  # Asynchronous intent can outlive its underlying evidence.
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["control"])
        keys = world.calls[-1][1]
        self.assertTrue(300 <= keys["ms"] <= 450)
        self.assertEqual(keys["stop_on"], ("death",))
        self.assertAlmostEqual(state.pos[0], 1.5)
        self.assertEqual(decision.skill.verify_done(state), "")
        state.set_safety_intent(hazards[0])
        self.assertFalse(_is_urgent_escape_hazard(state))
        self.assertEqual(planner.choose_urgent_survival_or_safe_mode(state).skill.name, "eat_food")

    def test_soul_fire_without_a_safe_side_does_not_move_or_dispatch_scout(self):
        world = _FireWorld(fire="soul_fire", sides=((1, 0), (0, 1)))
        world.blocks.update({(1, 65, 0): "stone", (0, 64, 1): "fire"})
        ex, state = world.session()
        state.drain(world)
        world.hurt()
        state.drain(world)
        skill = EmergencyEscape(intent="douse")
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertFalse(ex.acts)
        with patch("mcagent.runtime.time.monotonic", return_value=time.monotonic() + 5):
            self.assertTrue(_is_urgent_escape_hazard(state))
            decision = RulePlanner(min_verified="offline", registry={"gather_wood": _GatherWood}).choose(state)
            self.assertIsNone(decision.skill)

    def test_unmoved_press_only_tries_a_different_observed_side_next_time(self):
        world = _FireWorld(sides=((-1, 0), (1, 0)))
        ex, state = world.session()
        state.drain(world)
        world.hurt()
        state.drain(world)
        world.motion = 0.0
        with self.assertRaises(Replan):
            drive(EmergencyEscape(intent="douse"), ex, state)
        first = world.calls[-1][1]["yaw"]
        world.motion = 1.0
        world.hurt()
        state.drain(world)
        drive(EmergencyEscape(intent="douse"), ex, state)
        self.assertAlmostEqual(abs(first - world.calls[-1][1]["yaw"]), math.pi)
        self.assertEqual(ex.acts, ["control", "control"])

    def test_center_cell_change_does_not_prove_clear_of_fire(self):
        world = _FireWorld(sides=((1, 0),))
        world.motion = 0.6  # Center reaches x=1.1 but the player still overlaps fire at x=0.
        ex, state = world.session()
        state.drain(world)
        world.hurt()
        state.drain(world)
        skill = EmergencyEscape(intent="douse")
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(math.floor(state.pos[0]), 1)
        self.assertTrue(skill.verify_done(state))
        self.assertTrue(_is_urgent_escape_hazard(state))

    def test_old_or_previous_life_damage_and_residual_burning_are_not_contact(self):
        for source, age, death in (("in_fire", 30, False), ("in_fire", 0, True), ("on_fire", 0, False)):
            with self.subTest(source=source, age=age, death=death):
                world = _FireWorld(fire="air", sides=((1, 0),))
                ex, state = world.session()
                state.drain(world)
                world.hurt(source, age=age)
                if death:
                    world.events_log.extend([{"type": "death", "seq": 2}, {"type": "spawn", "seq": 3}])
                state.drain(world)
                self.assertFalse(_is_urgent_escape_hazard(state))
                drive(EmergencyEscape(intent="douse"), ex, state)
                self.assertFalse(ex.acts)

    def test_contact_memory_scopes_landing_after_respawn_and_rechecks_removed_fire(self):
        world = _FireWorld(fire="air", sides=((1, 0),))
        ex, state = world.session()
        self.assertTrue(_standable_cell(ex, (0, 64, 0)))  # Cache predates the fire.
        world.blocks[(0, 64, 0)] = "fire"
        state.drain(world)
        world.hurt()
        state.drain(world)
        drive(EmergencyEscape(intent="douse"), ex, state)
        world.events_log.extend([{"type": "death", "seq": 2}, {"type": "spawn", "seq": 3}])
        state.drain(world)
        world.st["dimension"] = "the_nether"
        world.blocks[(0, 64, 0)] = "air"
        state.refresh_status(world, max_age_s=0)
        self.assertTrue(_standable_cell(ex, (0, 64, 0)))
        world.st["dimension"] = "overworld"
        state.refresh_status(world, max_age_s=0)
        world.blocks[(0, 64, 0)] = "fire"
        with self.assertRaises(NavRouteBlocked):
            drive(move_segmented(ex, state, (0.5, 64, 0.5), rng=0, avoid_water=False), ex)
        self.assertFalse(_standable_cell(ex, (0, 64, 0)))
        world.blocks[(0, 64, 0)] = "air"
        self.assertTrue(_standable_cell(ex, (0, 64, 0)))

    def test_mainloop_does_not_start_wood_selected_before_fire_event(self):
        world = _FireWorld(sides=((1, 0),))
        state = State()
        ex = CountingExecutor(world, state)

        class _LateEventPlanner(CampaignPlanner):
            delivered = False

            def select(self, state, failures):
                if not self.delivered:
                    self.delivered = True
                    world.hurt()
                    state.drain(world)
                    return PlanDecision(_GatherWood(), "rule", "selected before fire event")
                return super().select(state, failures)

        planner = _LateEventPlanner(mode="focus", focus_skill="gather_wood", min_verified="offline",
                                    registry={"gather_wood": _GatherWood, "emergency_escape": EmergencyEscape})
        loop = MainLoop(world, state, ex, planner, config=LoopConfig(max_steps=1, enable_monitor=False,
                        enable_mob_relog=False, enable_roadside_scan=False), log=lambda *_: None)
        loop.run()
        self.assertEqual(ex.acts, ["control"])
