"""Offline landmark travel: small hits, safety handoff, and bounded route resumption."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision
from mcagent.runtime import EnvBlocked
from mcagent.skills import landmark_nav as nav
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.t2_overworld import HarvestHoneyAndWax
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class LandmarkWorld(GridWorld):
    def __init__(self, **kwargs):
        super().__init__(blocks={(x, 63, 0): "stone" for x in range(101)}, **kwargs)
        self.st.update(dimension="overworld", time_of_day=1000)

    def find_blocks(self, **kwargs):
        return {"blocks": []}


    def wait_ready(self, timeout=120):
        return self.status()

    def advancements(self, **kwargs):
        return {"completed": []}


class LandmarkResumeTests(unittest.TestCase):
    anchor = (92, 64, 0)

    def setUp(self):
        self.world = LandmarkWorld(items={"campfire": 1, "glass_bottle": 1})
        self.ex, self.state = self.world.session()
        self.memo = memo_for(self.state)
        self.memo.record_landmark("bee_nest", self.anchor)

    def route(self):
        return nav.goto_known_landmark_or_biome(self.ex, self.state, "bee_nest", resume_key="honey")

    def test_one_point_hurt_stop_retries_same_hop_and_continues(self):
        move = self.world.move_to
        targets = []

        def hurt_once(*args, **kwargs):
            targets.append(kwargs["pos"])
            if len(targets) == 1:
                self.world.st["health"] -= 1
                raise ApiError("interrupted", extra={"cause": "hurt", "health": 19})
            return move(*args, **kwargs)

        with patch.object(self.world, "move_to", side_effect=hurt_once):
            drive(self.route(), self.ex)
        self.assertEqual(targets[:2], [[27.5, 64, 0.5]] * 2)
        self.assertEqual(self.world.st["pos"], [92.5, 64, 0.5])

    def test_five_point_loss_preserves_completed_hop_and_skill_target(self):
        skill = HarvestHoneyAndWax()
        self.assertFalse(skill.step(self.ex, self.state))
        self.assertEqual(skill.last["pos"], [27.5, 64, 0.5])
        self.world.st["health"] -= 5
        with self.assertRaises(nav.LandmarkTravelPaused):
            skill.step(self.ex, self.state)
        self.assertFalse(self.memo.is_blocked(self.anchor, category="landmark"))
        self.world.st["pos"] = [24.5, 64, 0.5]  # Escape displaced the bot off the completed hop.
        self.memo.record_landmark("bee_nest", (35, 64, 0))
        with patch.object(nav, "select_landmark_anchor", side_effect=AssertionError("reselected anchor")):
            with self.assertRaisesRegex(EnvBlocked, "未找到蜂巢或蜂箱"):
                drive(HarvestHoneyAndWax(), self.ex, self.state)
        self.assertEqual(self.world.st["pos"], [92.5, 64, 0.5])
        self.assertNotEqual(self.world.calls[1][1]["pos"], [27.5, 64, 0.5])

    def test_unfinished_hop_reused_and_fourth_resume_cools_anchor(self):
        def interrupt(*args, **kwargs):
            self.state.set_safety_intent({"kind": "flee", "severity": "urgent"})
            self.ex._preempt_epoch += 1
            return {"pos": self.world.st["pos"], "interrupted_by": "stop"}

        with patch.object(self.world, "move_to", side_effect=interrupt) as move:
            for _ in range(4):
                with self.assertRaises(nav.LandmarkTravelPaused):
                    drive(self.route(), self.ex)
                self.assertFalse(self.memo.is_blocked(self.anchor, category="landmark"))
                self.state.set_safety_intent(None)
            with self.assertRaises(nav.LandmarkRouteBlocked):
                drive(self.route(), self.ex)
        self.assertEqual([c.kwargs["pos"] for c in move.call_args_list], [[27.5, 64, 0.5]] * 4)
        self.assertTrue(self.memo.is_blocked(self.anchor, category="landmark"))

    def test_departure_thresholds(self):
        for night, hp, distance, expected in (
            (False, 7, 9, True), (False, 6, 9, False),
            (True, 11, 9, True), (True, 10, 8, True),
            (True, 9, 9, False), (True, 11, 7, False),
        ):
            with self.subTest(night=night, hp=hp, distance=distance):
                st = {**self.state.st, "health": hp, "nearest_hostile": {"name": "zombie", "dist": distance}}
                self.assertEqual(nav.landmark_travel_ready(self.state, st, night=night), expected)

    def test_small_hit_to_six_holds_the_route_until_health_recovers(self):
        self.world.st["health"] = 7
        route = self.route()
        next(route)
        self.world.st["health"] = 6
        with self.assertRaises(nav.LandmarkTravelPaused):
            drive(route, self.ex)
        with self.assertRaises(EnvBlocked):
            drive(self.route(), self.ex)
        self.assertEqual(self.ex.acts, ["move_to"])
        self.assertFalse(self.memo.is_blocked(self.anchor, category="landmark"))
        self.world.st["health"] = 7
        drive(self.route(), self.ex)
        self.assertEqual(self.world.st["pos"], [92.5, 64, 0.5])

    def test_aborted_generator_waits_for_safety_intent_to_clear(self):
        route = self.route()
        first = next(route)
        self.state.set_safety_intent({"kind": "flee"})
        route.close()
        with self.assertRaises(EnvBlocked) as caught:
            drive(self.route(), self.ex)
        self.assertEqual(caught.exception.wake_on, "health_or_clear_area")
        self.assertEqual(self.ex.acts, ["move_to"])

        self.state.set_safety_intent(None)
        steps = drive(self.route(), self.ex)
        self.assertNotIn(first["pos"], [step["pos"] for step in steps])
        self.assertEqual(self.world.st["pos"], [92.5, 64, 0.5])

    def test_main_loop_does_not_charge_paused_honey_skill_a_failure(self):
        planner = CampaignPlanner(mode="focus", focus_skill="harvest_honey_wax")
        loop = MainLoop(self.world, self.state, self.ex, planner, log=lambda *_: None,
                        config=LoopConfig(max_steps=2, enable_monitor=False, enable_roadside_scan=False,
                                          enable_mob_relog=False))
        first, second = HarvestHoneyAndWax(), HarvestHoneyAndWax()
        move = self.world.move_to

        def take_hit(*args, **kwargs):
            result = move(*args, **kwargs)
            if len(self.world.calls) == 1:
                self.world.st["health"] = 15
            return result

        def select(state, recent_failures):
            if not self.world.calls:
                return PlanDecision(first, "rule", "出发找蜂巢")
            self.assertFalse(first.is_cooling())
            self.assertEqual(list(recent_failures), [])
            return PlanDecision(second, "rule", "恢复后继续找蜂巢")

        with (patch.dict(_COOLDOWN, clear=True),
              patch.object(self.world, "move_to", side_effect=take_hit),
              patch.object(planner, "select", side_effect=select)):
            result = loop.run()
        self.assertEqual(result.skills_replan, 0)
        self.assertEqual([params["pos"] for action, params in self.world.calls if action == "move_to"],
                         [[27.5, 64, 0.5], [54.5, 64, 0.5]])
