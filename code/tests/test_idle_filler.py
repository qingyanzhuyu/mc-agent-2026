from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config, RequestDeadlineExceeded, request_deadline
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision
from mcagent.runtime import EnvBlocked
from mcagent.skills import Skill, rec
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from tests.test_cooldown_state_machine import _FakeClock
from tests.test_loop_soak import RichGridWorld
from tests.test_phase1_mine_return_shelter_death import _sealed_room, _sealed_session
from tests.test_sprint15_shelter_and_fixes import _Sprint15World


class IdleFillerTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock(initial=0)
        self.planner = CampaignPlanner(clock=self.clock)
        self.idle = PlanDecision(None, "idle", "候选技能均在冷却", cooldown_blocked=True)

    def test_underground_filler_mines_only_reachable_observed_ore(self):
        world = RichGridWorld(blocks={(0, 63, 0): "stone", (-2, 65, 0): "coal_ore",
                                      (3, 65, 0): "iron_ore", (1, 65, 0): "stone",
                                      (7, 65, 0): "iron_ore"}, items={"iron_pickaxe": 1})
        ex, state = world.session()
        remember_underground(state)
        dec = self.planner._choose_idle_filler(state, self.idle)
        self.assertTrue(dec.filler)
        drive(dec.skill, ex, state)
        self.assertEqual(state.count("coal_ore"), 1)
        self.assertEqual(world.blocks[(7, 65, 0)], "iron_ore")
        self.assertEqual(world.blocks[(3, 65, 0)], "iron_ore")
        self.assertNotIn("move_to", ex.acts)

    def test_underground_replaces_low_durability_pick_without_moving(self):
        world = RichGridWorld(pos=(0.5, 34, 0.5), blocks={
            (0, 33, 0): "stone", (0, 36, 0): "stone", (1, 34, 0): "crafting_table",
        }, items={"stone_pickaxe": 1, "cobblestone": 3, "stick": 2})
        ex, state = world.session()
        inventory = world.inventory()
        next(stack for stack in inventory["items"] if stack["name"] == "stone_pickaxe")["durability"] = [29, 131]
        state.set_inventory(inventory)
        remember_underground(state)
        dec = self.planner._choose_idle_filler(state, self.idle)
        drive(dec.skill, ex, state)
        self.assertEqual(state.count("stone_pickaxe"), 2)
        self.assertNotIn("move_to", ex.acts)

    def test_day_surface_tops_up_two_logs(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000)
        _, state = world.session()
        dec = self.planner._choose_idle_filler(state, self.idle)
        self.assertTrue(dec.filler)
        self.assertEqual((dec.skill.name, dec.skill.args["count"]), ("gather_wood", 2))

    def test_sealed_cave_loads_food_without_leaving(self):
        world = _Sprint15World(blocks=_sealed_room(), items={"beef": 1, "coal": 1, "furnace": 1})
        ex, state = _sealed_session(world)
        pos = list(state.pos)
        dec = self.planner._choose_idle_filler(state, PlanDecision(None, "idle", "封口洞内等天亮", idle_wake_on="day"))
        self.assertTrue(dec.filler)
        self.assertEqual(dec.skill.name, "gather_food")
        drive(dec.skill, ex, state)
        self.assertEqual(state.pos, pos)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("beef"), 0)
        self.assertTrue(any(lease.expected_output == "cooked_beef" for lease in lease_book_for(state).active_leases()))

    def test_safety_wait_and_emergency_take_priority(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000)
        _, state = world.session()
        for idle in (PlanDecision(None, "idle", "复核危险", safety_escape=True),
                     PlanDecision(None, "idle", "等待回血", idle_wake_on="health_recovered")):
            self.assertIsNone(self.planner._choose_idle_filler(state, idle))
        state.set_safety_intent({"kind": "heal", "severity": "urgent"})
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))
        state.set_safety_intent(None)
        state.safe_mode_until = time.monotonic() + 60
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))

    def _run_one_gap(self, skill):
        world = RichGridWorld()
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        loop = MainLoop(world, state, ex, self.planner, clock=self.clock, sleep=self.clock.sleep,
                        config=LoopConfig(enable_monitor=False, enable_roadside_scan=False, idle_sleep_s=0))
        with (patch.object(self.planner, "select", return_value=PlanDecision(None, "idle", "无可派发工作")) as select,
              patch.object(self.planner, "_choose_idle_filler", return_value=PlanDecision(
                  skill, "idle_filler", "填充", filler=True)),
              patch("mcagent.loop.brake_ledger.record_failure") as brake,
              patch.object(self.planner, "record_environment_block") as env,
              patch.object(self.planner, "record_skill_outcome") as outcome):
            result = loop.run()
        self.assertEqual(select.call_count, 2)  # Replan immediately, no second filler in this gap.
        brake.assert_not_called()
        env.assert_not_called()
        outcome.assert_not_called()
        self.assertIsNone(loop._fast_fail_streak)
        self.assertFalse(loop.recent_failures)
        return result

    def test_filler_miss_does_not_pollute_objective_backoff(self):
        class Miss(Skill):
            def step(self, *_):
                raise EnvBlocked("补给未找到", missing_predicate="food", searched_volume="当前站位",
                                 wake_on="cooldown", retry_after_s=10)

        self._run_one_gap(Miss())
        self.assertEqual(self.clock(), 0.0)

    def test_budget_stops_before_the_next_action(self):
        calls = []
        clock = self.clock

        class LongWork(Skill):
            def run(self, ex, state):
                calls.append("first")
                clock.sleep(30)
                yield rec("first")
                calls.append("second")
                yield rec("second")

        self._run_one_gap(LongWork())
        self.assertEqual(calls, ["first"])

    def test_request_budget_caps_in_flight_http_and_rejects_later_work(self):
        client = Client(Config("http://example.invalid", "", "", max_rps=100_000), log=lambda *_: None)
        client.token = "test"
        with patch.object(client.session, "get") as get:
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"ok": True, "result": {"ready": True}}
            with request_deadline(30, self.clock):
                self.clock.advance(27)
                self.assertTrue(client.status()["ready"])
                self.assertEqual(get.call_args.kwargs["timeout"].total, 3)
                self.clock.advance(3)
                with self.assertRaises(RequestDeadlineExceeded):
                    client.status()
            self.assertEqual(get.call_count, 1)
            self.assertTrue(client.status()["ready"])
            self.assertEqual(get.call_args.kwargs["timeout"], 10)


if __name__ == "__main__":
    unittest.main()
