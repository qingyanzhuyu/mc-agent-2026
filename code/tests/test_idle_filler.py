from __future__ import annotations

import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.client import Client, Config, RequestDeadlineExceeded, request_deadline
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision
from mcagent.loop.starter_skills import GatherWood, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import Skill, rec
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.idle_work import IdleSeeds
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from tests.test_cooldown_state_machine import _FakeClock
from tests.test_loop_soak import RichGridWorld
from tests.test_phase1_mine_return_shelter_death import _sealed_room, _sealed_session
from tests.test_sprint15_shelter_and_fixes import _Sprint15World


class _IdleMineWorld(RichGridWorld):
    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        worn = next((stack for stack in inv["items"] if stack["name"] == "stone_pickaxe"), None)
        if worn is not None:
            copies = worn["count"]
            worn.update(count=1, durability=[7, 131])
            inv["held"] = worn.copy()
            # A newly crafted pick is a separate, undamaged stack.
            inv["items"].extend(
                {"name": "stone_pickaxe", "count": 1, "slot": len(self.items) + i, "durability": [131, 131]}
                for i in range(copies - 1)
            )
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is not None:
            self._need(tool)
        return {**super().dig(pos, collect, stop_on=stop_on), "tool": tool}


def _mine_tunnel():
    return {(x, y, z): "andesite" for x in range(-2, 3) for z in range(-2, 3)
            for y in range(33, 38) if (x, y, z) not in ((0, 34, 0), (0, 35, 0))}


class IdleFillerTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock(initial=0)
        self.planner = CampaignPlanner(clock=self.clock)
        self.idle = PlanDecision(None, "idle", "等待候选技能", cooldown_remaining_s=20)
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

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

    def _mine_pick_session(self, blocks, **stock):
        world = _IdleMineWorld(pos=(0.5, 34, 0.5), blocks=blocks,
                               items={"cobblestone": 3, "stick": 2, **stock})
        world.st.update(is_day=True, dimension="overworld")
        ex, state = world.session()
        remember_underground(state)
        self.planner.rules.station_client = world
        return world, ex, state

    def test_underground_reuses_reachable_table_without_wood_or_a_pick(self):
        table = (1, 34, 0)
        blocks = {**_mine_tunnel(), table: "crafting_table"}
        world, ex, state = self._mine_pick_session(blocks)
        dec = self.planner._choose_idle_filler(state, self.idle)
        drive(dec.skill, ex, state)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(world.blocks, blocks)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_underground_carves_one_recess_for_spare_pick_and_reclaims_table(self):
        blocks = _mine_tunnel()
        world, ex, state = self._mine_pick_session(
            blocks, stone_pickaxe=1, cobblestone=423, stick=4, spruce_log=3,
        )
        dec = self.planner._choose_idle_filler(state, self.idle)
        self.assertEqual((dec.skill.name, dec.skill.args["item"]), ("idle_gear", "stone_pickaxe"))
        steps = drive(dec.skill, ex, state)
        carve, place, reclaim = [step for step in steps if step["op"] in ("dig", "place")]
        self.assertEqual((carve["op"], place["op"], reclaim["op"]), ("dig", "place", "dig"))
        self.assertEqual(carve["pos"], place["pos"])
        self.assertEqual(place["pos"], reclaim["pos"])
        self.assertEqual(state.pos, [0.5, 34, 0.5])
        self.assertNotIn("move_to", ex.acts)
        del blocks[tuple(carve["pos"])]
        self.assertEqual(world.blocks, blocks)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual([stack["durability"][0] for stack in state.inventory["items"]
                          if stack["name"] == "stone_pickaxe"], [7, 131])

    def test_underground_skips_spare_pick_without_a_usable_table_plan(self):
        blocks = {**_mine_tunnel(), (2, 34, 0): "crafting_table"}
        for stock, expected in (
            ({"stone_pickaxe": 1}, "idle_ore"),
            ({"stone_pickaxe": 1, "oak_planks": 2, "spruce_planks": 2}, "idle_ore"),
            ({"spruce_log": 3}, None),
        ):
            with self.subTest(stock=stock):
                _, _, state = self._mine_pick_session(blocks, **stock)
                dec = self.planner._choose_idle_filler(state, self.idle)
                self.assertEqual(dec.skill.name if dec else None, expected)

    def test_day_surface_tops_up_two_logs(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000)
        _, state = world.session()
        dec = self.planner._choose_idle_filler(state, self.idle)
        self.assertTrue(dec.filler)
        self.assertEqual((dec.skill.name, dec.skill.args["count"]), ("gather_wood", 2))

    def test_known_cooldown_under_eight_seconds_keeps_mainline_wait(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000)
        _, state = world.session()
        self.assertIsNone(self.planner._choose_idle_filler(state, replace(self.idle, cooldown_remaining_s=7.9)))
        dec = self.planner._choose_idle_filler(state, replace(self.idle, cooldown_remaining_s=8))
        self.assertEqual(dec.skill.name, "gather_wood")

    def test_only_confirmed_waits_allow_filler(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000)
        _, state = world.session()
        unknown = replace(self.idle, cooldown_remaining_s=None, cooldown_blocked=True)
        self.assertIsNone(self.planner._choose_idle_filler(state, unknown))
        self.assertEqual(self.planner._choose_idle_filler(state, replace(unknown, env_stalled=True)).skill.name,
                         "gather_wood")

    def test_day_surface_clears_sixteen_blocks_and_fifteen_seconds_since_hurt(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000, nearest_hostile={"type": "zombie", "dist": 12.6})
        _, state = world.session()
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))
        world.st["nearest_hostile"]["dist"] = 20
        state.set_status(world.status())
        state.last_hurt_at = time.monotonic() - 10
        state.last_hurt_info = {"source": "zombie"}
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))
        state.last_hurt_at -= 6
        self.assertEqual(self.planner._choose_idle_filler(state, self.idle).skill.name, "gather_wood")

    def test_empty_inventory_can_cut_nearby_logs_during_mainline_wood_cooldown(self):
        world = RichGridWorld(blocks={(0, 63, 0): "oak_log", (2, 64, 0): "oak_log",
                                      (2, 65, 0): "oak_log", (5, 64, 0): "oak_log"})
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        wood = GatherWood(count=2)
        with patch.dict(_COOLDOWN, {wood.cooldown_key(state): time.time() + 60}):
            dec = self.planner._choose_idle_filler(state, self.idle)
            self.assertTrue(dec.filler)
            drive(dec.skill, ex, state)
            self.assertTrue(wood.is_cooling(state))
        self.assertEqual(state.count("oak_log"), 2)
        self.assertEqual(world.blocks[(0, 63, 0)], "oak_log")
        self.assertEqual(world.blocks[(5, 64, 0)], "oak_log")
        self.assertEqual(ex.acts, ["dig", "dig"])

    def test_sealed_cave_cooks_and_recovers_temporary_furnace_without_leaving(self):
        class PickAwareWorld(_Sprint15World):
            def dig(self, pos, collect=True, *, stop_on=None, tool=None):
                if self.blocks.get(tuple(pos)) == "furnace":
                    assert tool == "stone_pickaxe"
                return super().dig(pos, collect=collect, stop_on=stop_on)

        world = PickAwareWorld(blocks=_sealed_room(),
                               items={"beef": 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1})
        ex, state = _sealed_session(world)
        pos = list(state.pos)
        dec = self.planner._choose_idle_filler(state, PlanDecision(None, "idle", "封口洞内等天亮", idle_wake_on="day"))
        self.assertTrue(dec.filler)
        self.assertEqual(dec.skill.name, "gather_food")
        book = lease_book_for(state)

        def finish_batch(_seconds):
            lease, = book.active_leases()
            self.assertEqual(world.furnace_in.pop(lease.pos), {"beef": 1})
            self.assertEqual(world.furnace_fuel.pop(lease.pos), {"coal": 1})
            world.furnace_out[lease.pos] = {"cooked_beef": 1}

        with patch("mcagent.skills.shelter_work.sleep", side_effect=finish_batch):
            drive(dec.skill, ex, state)
        self.assertEqual(state.pos, pos)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("beef"), 0)
        self.assertEqual(state.count("cooked_beef"), 1)
        self.assertEqual(state.count("furnace"), 1)
        self.assertFalse(book.active_leases())

    def test_recovery_wait_cooks_without_approaching_distant_furnace_or_lease(self):
        near, far = (1, 64, 0), (7, 64, 0)
        world = _Sprint15World(blocks={(0, 63, 0): "stone", near: "furnace", far: "furnace"},
                               items={"beef": 1, "coal": 1})
        world.st["health"] = 4
        ex, state = world.session()
        state.set_safety_intent({"kind": "eat", "severity": "soft", "has_food": False})
        book = lease_book_for(state)
        book.register_lease(far, dimension="overworld", station_kind="furnace", input_item="beef",
                            expected_output="cooked_beef", count=1, consumer="gather_food", started_at=0)
        idle = PlanDecision(None, "idle", "等待食物或回血", idle_wake_on="food_or_health_recovered")
        skill = self.planner._choose_idle_filler(state, idle).skill
        window_view = world.window_view

        def view(target, **kwargs):
            if world.furnace_in.get(near, {}).get("beef") and world.furnace_fuel.get(near, {}).get("coal"):
                world.furnace_in[near].clear()
                world.furnace_fuel[near].clear()
                world.furnace_out[near] = {"cooked_beef": 1}
            return window_view(target, **kwargs)

        with patch.object(world, "window_view", side_effect=view):
            drive(skill, ex, state)
        self.assertEqual(state.count("cooked_beef"), 1)
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual({tuple(fields["target"]["pos"]) for op, fields in world.calls
                          if op in ("window_view", "window_act")}, {near})
        self.assertEqual(book.get_lease(far, dimension="overworld").approach_failures, 0)

    def test_recovery_wait_does_not_foray_even_with_prey_seeds_or_ore(self):
        world = RichGridWorld(blocks={(0, 63, 0): "grass_block", (1, 64, 0): "coal_ore"},
                              items={"oak_log": 8, "stone_pickaxe": 1})
        world.st.update(is_day=True, time_of_day=4000, health=4)
        _, state = world.session()
        idle = PlanDecision(None, "idle", "等待回血", idle_wake_on="health_recovered")
        with patch("mcagent.loop.idle_filler._nearby_prey", return_value=True):
            self.assertIsNone(self.planner._choose_idle_filler(state, idle))
        remember_underground(state)
        self.assertIsNone(self.planner._choose_idle_filler(state, idle))

    def test_recovery_wait_crafts_at_current_stance_but_not_under_threat(self):
        for item, supplies in (("stone_pickaxe", {"cobblestone": 3, "stick": 2}),
                               ("furnace", {"cobblestone": 8})):
            with self.subTest(item=item):
                world = RichGridWorld(blocks={(0, 63, 0): "stone", (1, 64, 0): "crafting_table"}, items=supplies)
                world.st.update(is_day=True, time_of_day=4000, health=4)
                ex, state = world.session()
                loop = self._loop(world, ex, state)
                idle = PlanDecision(None, "idle", "等待回血", idle_wake_on="health_recovered")
                state.set_status({**world.status(), "nearest_hostile": {"name": "zombie", "dist": 15.9}})
                self.assertIsNone(self.planner._choose_idle_filler(state, idle))
                state.set_status(world.status())
                state.last_hurt_at = time.monotonic()
                state.last_hurt_info = {"source": "zombie"}
                self.assertIsNone(self.planner._choose_idle_filler(state, idle))
                state.clear_recent_hurt()
                state.set_safety_intent({"kind": "heal", "severity": "soft"})
                inventory = world.inventory

                start = self.clock()

                def select(*_):
                    if self.clock() == start:
                        self.clock.advance(1)
                    return idle

                with (patch.object(self.planner, "select", side_effect=select),
                      patch.object(world, "inventory", side_effect=lambda: {**inventory(), "empty_slots": 20})):
                    result = loop.run()
                self.assertEqual((result.skills_completed, state.count(item), ex.acts), (1, 1, ["craft"]))

    def test_recovery_wait_does_not_walk_to_out_of_reach_worktable(self):
        world = RichGridWorld(blocks={(0, 63, 0): "stone", (7, 64, 0): "crafting_table"},
                              items={"cobblestone": 3, "stick": 2})
        world.st.update(is_day=True, time_of_day=4000, health=4)
        ex, state = world.session()
        idle = PlanDecision(None, "idle", "等待回血", idle_wake_on="health_recovered")
        skill = self.planner._choose_idle_filler(state, idle).skill
        with self.assertRaisesRegex(EnvBlocked, "没有找到已核实可达的工作台"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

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

    def _loop(self, world, ex, state, *, idle_sleep_s=0):
        return MainLoop(world, state, ex, self.planner, clock=self.clock, sleep=self.clock.sleep,
                        config=LoopConfig(enable_monitor=False, enable_roadside_scan=False, idle_sleep_s=idle_sleep_s))

    def test_no_filler_on_a_subsecond_idle_transition(self):
        world = RichGridWorld(items={"oak_log": 3})
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        loop = self._loop(world, ex, state)

        def idle(*_):
            self.clock.advance(0.85)
            return self.idle

        with patch.object(self.planner, "select", side_effect=idle):
            result = loop.run()
        self.assertEqual((result.skills_completed, result.skills_replan, ex.acts), (0, 0, []))

    def test_tier_one_resumes_mainline_before_filler(self):
        world = RichGridWorld(items={"oak_log": 3}, blocks={(0, 63, 0): "grass_block", (2, 64, 0): "oak_log"})
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        loop = self._loop(world, ex, state, idle_sleep_s=0.2)
        wood = GatherWood(count=1)

        def select(state, _):
            self.assertLess(choose.call_count, 8, "Tier 1 未在有界次数内恢复主线")
            if self.clock() == 0:
                self.clock.advance(1.5)
            if state.count("oak_log") >= 4:
                return PlanDecision(None, "idle", "完成", stop_episode=True)
            if wood.is_cooling(state):
                return replace(self.idle, cooldown_blocked=True, blocked_goal_id="prep_wood")
            return PlanDecision(wood, "rule", "主线补木")

        with (patch.dict(_COOLDOWN, {wood.cooldown_key(state): time.time() + 60}),
              patch.object(self.planner, "select", side_effect=select) as choose):
            result = loop.run()
        self.assertEqual(loop.failure_escalations, ["local_retry"])
        self.assertEqual((result.skills_completed, result.skills_replan, state.count("oak_log")), (1, 0, 4))

    def test_no_grass_cools_idle_seeds_then_keeps_attempted_chunk_paused(self):
        world = RichGridWorld(pos=(-0.5, 64, 0.5), blocks={(-1, 63, 0): "dirt"}, items={"oak_log": 8})
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        loop = self._loop(world, ex, state)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.enterContext(patch("mcagent.skills.base.time.time", side_effect=self.clock))

        def idle(*_):
            if self.clock() == 0:
                self.clock.advance(1)
            return self.idle

        with (patch.object(self.planner, "select", side_effect=idle),
              patch.object(self.planner, "record_environment_block") as env,
              patch("mcagent.loop.brake_ledger.record_failure") as brake):
            result = loop.run()
        self.assertEqual(result.skills_replan, 1)
        env.assert_not_called()
        brake.assert_not_called()
        self.assertFalse(loop.recent_failures)
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))
        origin = list(state.pos)
        state.set_status({**world.status(), "pos": [0.5, 64, 0.5]})
        self.clock.advance(59)
        self.assertTrue(IdleSeeds().is_cooling(state))
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))
        self.clock.advance(1)
        self.assertEqual(self.planner._choose_idle_filler(state, self.idle).skill.name, "idle_seeds")
        state.set_status({**world.status(), "pos": origin})
        self.assertIsNone(self.planner._choose_idle_filler(state, self.idle))
        self.clock.advance(30)
        self.assertEqual(self.planner._choose_idle_filler(state, self.idle).skill.name, "idle_seeds")

    def test_idle_seed_dispatch_stops_at_one_seed_or_completed_without_hoe(self):
        for completed, hoe, seeds, expected in (
            (False, False, 0, "idle_seeds"),
            (False, True, 1, None),
            (True, False, 0, None),
            (True, True, 0, "idle_seeds"),
            (True, True, 1, None),
        ):
            with self.subTest(completed=completed, hoe=hoe, seeds=seeds):
                items = {"oak_log": 8}
                if hoe:
                    items["stone_hoe"] = 1
                if seeds:
                    items["wheat_seeds"] = seeds
                world = RichGridWorld(items=items)
                world.st.update(is_day=True, time_of_day=4000)
                _, state = world.session()
                self.planner.rules.completed_advancements = (
                    {"minecraft:husbandry/plant_seed"} if completed else set()
                )
                decision = self.planner._choose_idle_filler(state, self.idle)
                self.assertEqual(decision.skill.name if decision else None, expected)

    def _run_one_gap(self, skill):
        world = RichGridWorld()
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        loop = self._loop(world, ex, state)
        start = self.clock()

        def idle(*_):
            if self.clock() == start:
                self.clock.advance(1)
            return PlanDecision(None, "idle", "无可派发工作")

        with (patch.object(self.planner, "select", side_effect=idle) as select,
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

    def test_filler_failure_respects_cooldown_without_polluting_objective_backoff(self):
        def blocked(retry_after_s):
            return EnvBlocked("补给未找到", missing_predicate="food", searched_volume="当前站位",
                              wake_on="cooldown", retry_after_s=retry_after_s)

        class Miss(Skill):
            goal = "test:idle_filler_miss"

            def step(self, *_):
                raise error

        for error, skill_cooldown, expected in (
            (Replan("补给未找到"), 30.0, 60.0),
            (blocked(75.0), 30.0, 75.0),
            (blocked(10.0), 90.0, 90.0),
        ):
            with (self.subTest(error=error, skill_cooldown=skill_cooldown),
                  patch.dict(_COOLDOWN, clear=True),
                  patch("mcagent.skills.base.time.time", side_effect=self.clock)):
                miss = Miss()
                miss.cooldown_s = skill_cooldown
                self.assertEqual(self._run_one_gap(miss).skills_replan, 1)
                self.assertEqual(self.clock.sleeps, [])
                self.clock.advance(expected - 1)
                self.assertTrue(miss.is_cooling())
                self.clock.advance(1)
                self.assertFalse(miss.is_cooling())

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
