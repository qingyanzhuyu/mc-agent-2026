"""Offline coverage of suffocation preemption, retreat and independent clearance."""
from __future__ import annotations

import math
import threading
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop, RulePlanner
from mcagent.runtime import Replan, Safety, SafetyMonitor
from mcagent.skills.base import Skill, _COOLDOWN, rec
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class Tunnel(GridWorld):
    def __init__(self, *, safe_floor=True, obstruction="stone", lands=True):
        blocks = {(0, 23, 0): "stone", (0, 26, 0): "stone", (1, 23, 0): "stone"}
        if not safe_floor:
            del blocks[0, 23, 0]
        if obstruction:
            blocks[1, 25, 0] = obstruction
        super().__init__(pos=(0.5, 24, 0.5), blocks=blocks)
        self.st.update(dimension="overworld")
        self.lands = lands
        self.hits = []
        self.cut_removes_block = True
        self.harvest_tool_ok = True
        self.dig_started = threading.Event()
        self.dig_stopped = threading.Event()
        self.block_dig = False

    def hurt(self, source="in_wall", **fields):
        self.hits.append(dict(fields, seq=len(self.hits) + 1, type="hurt", source=source))
        self.st["health"] -= 1

    def events(self, since=0, limit=100):
        return {"events": self.hits[since:since + limit], "last_seq": min(since + limit, len(self.hits))}

    def control(self, **keys):
        self.calls.append(("control", keys))
        if self.lands and keys.get("forward") and abs(keys.get("yaw", 0) - math.pi / 2) < 0.01:
            self.st["pos"] = [0.5, 24, 0.5]
        # Even a stationary failure can have an apparently successful receipt.
        return {"pos": [0.5, 24, 0.5], "moved": 0.9}

    def wait_ready(self, timeout=120):
        return self.status()

    def advancements(self, **kwargs):
        return {"advancements": []}

    def get_block(self, pos, *, use_cache=True):
        block = super().get_block(pos)
        if block["name"] == "stone":
            block.update(diggable=True, harvest_tool_ok=self.harvest_tool_ok)
        return block

    def dig(self, pos, collect=True, *, stop_on=None):
        if self.block_dig:
            self.dig_started.set()
            if not self.dig_stopped.wait(2):
                raise AssertionError("safety never stopped the ordinary dig")
            raise ApiError("interrupted", "stopped")
        if not self.cut_removes_block:
            self.calls.append(("dig", {"pos": list(pos), "stop_on": stop_on}))
            raise ApiError("dig_unconfirmed", "block still present")
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def stop(self):
        self.dig_stopped.set()
        return super().stop()


class InWallEscapeTests(unittest.TestCase):
    def setup_tunnel(self, **kwargs):
        world = Tunnel(**kwargs)
        ex, state = world.session()
        state.drain(world)  # Start after the initial historical-event sync.
        world.st["pos"] = [1.4, 24, 0.5]
        state.set_status(world.status())
        return world, ex, state

    def choose(self, state):
        # A directed ordinary skill must also yield to the physical hazard.
        planner = CampaignPlanner(mode="focus", focus_skill="mine_stone", min_verified="offline")
        decision = planner.select(state, [])
        self.assertIsInstance(decision.skill, EmergencyEscape)
        self.assertEqual(decision.skill.args["intent"], "in_wall")
        self.assertTrue(decision.safety_escape)
        return decision.skill

    def test_g899_first_event_retreats_down_previous_tread_without_pathfinding(self):
        # G-899/card-000 HTTP seq 7121, 7221, 7283–7284 and 7291–7292.
        # Horizontal coordinates translated; the next tread past the landing is lower.
        class Stair(Tunnel):
            def control(self, **keys):
                self.calls.append(("control", keys))
                self.st["pos"] = [0.5, 63, -0.5]
                return {"pos": self.st["pos"]}

        world = Stair()
        world.blocks = {
            (0, 61, -2): "stone", (0, 62, -1): "stone", (0, 63, 0): "stone",
            (0, 64, 1): "stone", (0, 65, 1): "stone", (0, 65, -2): "stone",
        }
        world.st.update(pos=[0.6, 63, -0.5], health=20, nearest_hostile=None)
        ex, state = world.session()
        state.drain(world)
        world.st.update(pos=[0.5, 64, 0.4])
        state.set_status(world.status())
        world.st.update(pos=[0.4, 64, 0.7], health=19, speed=0)
        world.hits.extend([
            {"seq": 1, "type": "pickup", "t": 1796074339657, "item": "cobblestone", "count": 1},
            {"seq": 2, "type": "hurt", "t": 1796074340000, "health": 19, "damage": 1, "source": "in_wall"},
        ])
        monitor = SafetyMonitor(world, state, ex)
        self.assertEqual(monitor.tick(force_status=True)["kind"], "in_wall")
        skill = self.choose(state)
        flow = skill.run(ex, state)
        step = next(flow)
        self.assertEqual((step["op"], step["target"], step["first_hurt_seq"]), ("control", (0, 63, -1), 2))
        self.assertEqual([op for op, _ in world.calls], ["stop", "control"])
        keys = world.calls[-1][1]
        self.assertAlmostEqual(keys["yaw"], 0, delta=0.1)
        self.assertFalse(keys["jump"])
        self.assertEqual(keys["stop_on"], ("death",))

        world.hurt(t=1796074340405, health=18.8, damage=1)
        monitor.tick(force_status=True)
        with self.assertRaisesRegex(Replan, "窒息未解除"):
            next(flow)
        self.assertEqual(Safety().check(state)["kind"], "in_wall")
        self.assertEqual([op for op, _ in world.calls], ["stop", "control"])

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_fresh_dry_side_cell_without_footing_history(self):
        class SideExit(Tunnel):
            def control(self, **keys):
                self.calls.append(("control", keys))
                self.st["pos"] = [2.5, 24, 0.5]
                return {"pos": self.st["pos"]}

        world = SideExit(safe_floor=False, obstruction="bedrock")
        world.st["pos"] = [1.4, 24, 0.5]
        world.blocks[2, 23, 0] = "stone"
        ex, state = world.session()
        state.drain(world)
        world.hurt()
        state.drain(world)
        skill = self.choose(state)
        self.assertEqual([step["target"] for step in drive(skill, ex, state)], [(2, 24, 0)])
        self.assertAlmostEqual(world.calls[-1][1]["yaw"], -math.pi / 2)
        self.assertEqual(skill.verify_done(state), "")

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_repeated_hurt_disproves_apparent_clearance_and_forces_local_step(self):
        world, ex, state = self.setup_tunnel(obstruction=None)
        world.hurt()
        state.drain(world)
        events = world.events

        def hurt_once(**kwargs):
            world.events = events
            world.hurt()
            return events(**kwargs)

        world.events = hurt_once
        skill = self.choose(state)
        self.assertEqual([step["target"] for step in drive(skill, ex, state)], [(0, 24, 0)])
        self.assertEqual(skill.verify_done(state), "")

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_new_episode_can_preempt_again_inside_stop_cooldown(self):
        world, ex, state = self.setup_tunnel()
        monitor = SafetyMonitor(world, state, ex)
        world.hurt()
        monitor.tick(force_status=True)
        drive(self.choose(state), ex, state)
        world.st["pos"] = [1.4, 24, 0.5]
        world.hurt()
        monitor.tick(force_status=True)
        self.assertEqual([op for op, _ in world.calls], ["stop", "control", "stop"])
        with self.assertRaises(Replan):
            ex.move_to(pos=[48, 64, 48])
        self.assertEqual([op for op, _ in world.calls], ["stop", "control", "stop"])

    def test_events_read_across_backend_change_does_not_arm_old_hurt(self):
        world, _, state = self.setup_tunnel()
        world.hurt(t=1796074340000)
        old_events = world.events

        def change_backend(**kwargs):
            state.set_status({**world.status(), "server": "new_backend"})
            return old_events(**kwargs)

        world.events = change_backend
        state.drain(world)
        self.assertIsNone(state.get_in_wall())

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_first_hurt_preempts_dig_and_retreat_is_verified(self):
        world, ex, state = self.setup_tunnel()
        world.block_dig = True
        monitor = SafetyMonitor(world, state, ex)
        interrupted = []

        def dig():
            try:
                ex.dig([2, 24, 0])
            except Replan as err:
                interrupted.append(err)

        worker = threading.Thread(target=dig, daemon=True)
        worker.start()
        self.assertTrue(world.dig_started.wait(2))
        try:
            world.hurt("minecraft:inWall", likely_attacker={"name": "zombie"})
            hazard = monitor.tick(force_status=True)
        finally:
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual((hazard["kind"], hazard["severity"]), ("in_wall", "urgent"))
        self.assertEqual([h["kind"] for h in Safety().hazards(state)], ["in_wall"])
        self.assertEqual(len(interrupted), 1)

        skill = self.choose(state)
        flow = skill.run(ex, state)
        self.assertEqual(next(flow)["op"], "control")
        world.hurt("in_wall")
        monitor.tick(force_status=True)
        self.assertEqual([op for op, _ in world.calls], ["stop", "control"])
        # The extra event arrived before the post-action status and must not clear.
        with self.assertRaisesRegex(Replan, "窒息未解除"):
            next(flow)
        self.assertEqual(Safety().check(state)["kind"], "in_wall")
        # On the next decision the observed resting place is clear, and no hurt repeats.
        retry = self.choose(state)
        self.assertEqual(drive(retry, ex, state), [])
        self.assertEqual(retry.verify_done(state), "")
        self.assertFalse(any(h["kind"] == "in_wall" for h in Safety().hazards(state)))

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_verified_retreat_completes_after_one_short_control(self):
        world, ex, state = self.setup_tunnel()
        world.hurt()
        state.drain(world)
        skill = self.choose(state)
        self.assertEqual([step["op"] for step in drive(skill, ex, state)], ["control"])
        self.assertEqual(state.pos, [0.5, 24, 0.5])
        self.assertEqual(skill.verify_done(state), "")
        self.assertIsNone(Safety().check(state))

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_partial_retreat_slides_clear_or_cuts_from_resulting_stance(self):
        for clears_on_second_step in (True, False):
            with self.subTest(clears_on_second_step=clears_on_second_step):
                world, ex, state = self.setup_tunnel()
                world.st["pos"] = [1.5, 24, 0.5]
                state.set_status(world.status())
                world.hurt()
                state.drain(world)
                positions = iter((0.8, 0.5 if clears_on_second_step else 0.8))

                def control(**keys):
                    world.calls.append(("control", keys))
                    world.st["pos"][0] = next(positions)
                    return {"pos": world.st["pos"]}

                with patch.object(world, "control", side_effect=control):
                    skill = self.choose(state)
                    steps = drive(skill, ex, state)
                self.assertEqual([s["op"] for s in steps],
                                 ["control", "control"] if clears_on_second_step else ["control", "control", "dig"])
                first, second = (keys for op, keys in world.calls if op == "control")
                self.assertAlmostEqual(first["yaw"], second["yaw"])
                self.assertTrue(second["sneak"])
                self.assertLess(second["ms"], first["ms"])
                if not clears_on_second_step:
                    self.assertEqual(steps[-1]["pos"], [1, 25, 0])
                self.assertIsNone(Safety().check(state))

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_partial_retreat_does_not_continue_into_new_fluid(self):
        world, ex, state = self.setup_tunnel()
        world.hurt()
        state.drain(world)
        skill = self.choose(state)

        def control(**keys):
            world.st["pos"][0] = 0.8
            world.blocks[0, 24, 0] = "lava"
            return {"pos": world.st["pos"]}

        with patch.object(world, "control", side_effect=control) as move:
            with self.assertRaisesRegex(Replan, "窒息未解除"):
                drive(skill, ex, state)
        self.assertEqual(move.call_count, 1)
        self.assertEqual(ex.acts, ["control"])

    def test_missing_support_and_fake_control_receipt_keep_normal_mining_blocked(self):
        for safe_floor, expected_ops in ((False, []), (True, ["control", "control"])):
            with self.subTest(safe_floor=safe_floor):
                world, ex, state = self.setup_tunnel(safe_floor=safe_floor, lands=False, obstruction="bedrock")
                world.hurt()
                state.drain(world)
                with self.assertRaisesRegex(Replan, "窒息未解除"):
                    drive(self.choose(state), ex, state)
                self.assertEqual([op for op, _ in world.calls], expected_ops)
                # Other damage must not overwrite or time out an unresolved collision.
                world.hurt("fall")
                with patch("mcagent.runtime.time.monotonic", return_value=state.events_at + 10):
                    state.drain(world)
                    planner = RulePlanner(min_verified="offline", station_client=world)
                    self.assertEqual(planner.choose(state).skill.args["intent"], "in_wall")

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_digs_only_the_intersecting_non_support_block(self):
        world, ex, state = self.setup_tunnel(safe_floor=False)
        self.place_side_obstruction(world, state)
        world.hurt()
        state.drain(world)
        skill = self.choose(state)
        self.assertEqual([step["pos"] for step in drive(skill, ex, state)], [[2, 25, 0]])
        self.assertEqual(world.blocks[1, 23, 0], "stone")
        self.assertEqual(skill.verify_done(state), "")

    @staticmethod
    def place_side_obstruction(world, state):
        del world.blocks[1, 25, 0]
        world.blocks[2, 25, 0] = "stone"
        world.st["pos"] = [1.8, 24, 0.5]
        state.set_status(world.status())

    def test_blocked_cut_cannot_retry_during_same_episode(self):
        world, ex, state = self.setup_tunnel(safe_floor=False)
        self.place_side_obstruction(world, state)
        world.cut_removes_block = False
        for _ in range(2):
            world.hurt()
            state.drain(world)
            with self.assertRaisesRegex(Replan, "窒息未解除"):
                drive(self.choose(state), ex, state)
        self.assertEqual(world.calls, [("dig", {"pos": [2, 25, 0], "stop_on": ("death",)})])

    def test_never_cuts_shelter_seal_fluid_contact_or_without_compatible_tool(self):
        for reason in ("seal", "fluid", "tool", "eye_inside"):
            with self.subTest(reason=reason):
                world, ex, state = self.setup_tunnel(safe_floor=False)
                if reason != "eye_inside":
                    self.place_side_obstruction(world, state)
                if reason == "seal":
                    state.set_sealed_shelter({"dim": "overworld", "cap": (2, 25, 0), "pos": state.pos})
                elif reason == "fluid":
                    world.blocks[3, 25, 0] = "water"
                elif reason == "tool":
                    world.harvest_tool_ok = False
                world.hurt()
                state.drain(world)
                with self.assertRaisesRegex(Replan, "窒息未解除"):
                    drive(self.choose(state), ex, state)
                self.assertEqual(world.calls, [])

    def test_loop_stops_ordinary_mining_after_hurt_receipt_even_without_monitor(self):
        class MineStone(Skill):
            name = "mine_stone"
            goal = "acq:cobblestone"

            def run(self, ex, state):
                yield rec("dig", ex.dig([2, 24, 0]))

        class HurtWhileMining(Tunnel):
            def dig(self, pos, collect=True, *, stop_on=None):
                self.calls.append(("dig", {"pos": pos}))
                self.st["pos"] = [1.4, 24, 0.5]
                self.hurt()
                raise ApiError("interrupted", "Action dig interrupted by hurt", {"cause": "hurt"})

        world = HurtWhileMining(safe_floor=False, obstruction="bedrock")
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="mine_stone", min_verified="offline",
                                  registry={"mine_stone": MineStone, "emergency_escape": EmergencyEscape})
        config = LoopConfig(mode="focus", enable_monitor=False, enable_roadside_scan=False, idle_sleep_s=0)
        with patch.dict(_COOLDOWN, clear=True):
            result = MainLoop(world, state, ex, planner, config=config, log=lambda *_: None).run()
        self.assertEqual(result.skills_completed, 0)
        self.assertEqual([op for op, _ in world.calls], ["dig", "stop"])
        self.assertIn("窒息未解除", result.stop_reason)
        self.assertEqual(Safety().check(state)["kind"], "in_wall")

    def setup_gravel_edge(self):
        world, ex, state = self.setup_tunnel(safe_floor=False, obstruction=None)
        world.blocks[1, 24, -1] = world.blocks[1, 25, -1] = "gravel"
        world.st["pos"] = [1.5, 24, 0.3]  # Rounded shoulder touches the gravel column, not the body cells.
        world.hurt()
        state.set_status(world.status())
        state.drain(world)
        planner = RulePlanner(min_verified="offline", station_client=world)
        with self.assertRaisesRegex(Replan, "窒息未解除"):
            drive(self.choose(state), ex, state)
        self.assertEqual(world.calls, [])
        return world, state, planner, state.get_in_wall().observed_at

    def test_same_hurt_holds_instead_of_redispatching_but_new_hurt_preempts(self):
        world, state, planner, start = self.setup_gravel_edge()
        with patch("mcagent.runtime.time.monotonic", return_value=start + 2):
            for _ in range(4):
                decision = planner.choose_urgent_survival_or_safe_mode(state)
                self.assertIsNone(decision.skill)
                self.assertTrue(decision.safety_escape)

            world.blocks[1, 25, 0] = "stone"
            world.hurt()
            state.set_status(world.status())
            state.drain(world)
            self.assertEqual(planner.choose_urgent_survival_or_safe_mode(state).skill.args["intent"], "in_wall")

    def test_quiet_air_at_gravel_edge_releases_latch_without_a_retreat(self):
        world, state, planner, start = self.setup_gravel_edge()
        with patch("mcagent.runtime.time.monotonic", return_value=start + 9.9):
            self.assertIsNotNone(planner.choose_urgent_survival_or_safe_mode(state))
        world.items["stone_pickaxe"] = 1
        state.set_inventory(world.inventory())
        campaign = CampaignPlanner(mode="focus", focus_skill="mine_stone", min_verified="offline")
        campaign.rules.station_client = world
        with patch("mcagent.runtime.time.monotonic", return_value=start + 10):
            self.assertEqual(campaign.select(state, []).skill.name, "mine_stone")
            self.assertIsNone(state.get_in_wall())
            self.assertIsNone(state.get_recent_hurt(max_age_s=60))
        self.assertEqual(world.calls, [])

    def test_quiet_window_restarts_on_status_health_loss_even_after_healing(self):
        world, state, planner, start = self.setup_gravel_edge()
        with patch("mcagent.runtime.time.monotonic", return_value=start + 9):
            world.st["health"] -= 1
            state.set_status(world.status())
            world.st["health"] += 1
            state.set_status(world.status())
        with patch("mcagent.runtime.time.monotonic", return_value=start + 10):
            self.assertIsNotNone(planner.choose_urgent_survival_or_safe_mode(state))
            self.assertIsNotNone(state.get_in_wall())
        with patch("mcagent.runtime.time.monotonic", return_value=start + 19):
            self.assertIsNone(planner.choose_urgent_survival_or_safe_mode(state))

    def test_processed_hurt_can_retry_on_fresh_solid_but_not_unknown_head(self):
        world, state, planner, start = self.setup_gravel_edge()
        with patch("mcagent.runtime.time.monotonic", return_value=start + 11):
            world.blocks[1, 25, 0] = "stone"
            self.assertEqual(planner.choose_urgent_survival_or_safe_mode(state).skill.args["intent"], "in_wall")
            with patch.object(world, "get_block", side_effect=ApiError("not_loaded", "no terrain")):
                decision = planner.choose_urgent_survival_or_safe_mode(state)
                self.assertIsNone(decision.skill)
                self.assertIsNotNone(state.get_in_wall())

    @patch("mcagent.runtime._IN_WALL_QUIET_S", 0)
    def test_open_body_after_one_hurt_requires_no_action(self):
        world, ex, state = self.setup_tunnel(obstruction=None)
        world.hurt()
        state.drain(world)
        skill = self.choose(state)
        self.assertEqual(drive(skill, ex, state), [])
        self.assertIsNone(Safety().check(state))

    def test_other_hurt_and_previous_dimension_do_not_trigger_suffocation(self):
        world, _, state = self.setup_tunnel()
        for source in ("fall", "mob_attack"):
            world.hurt(source)
            state.drain(world)
            self.assertNotIn("in_wall", [h["kind"] for h in Safety().hazards(state)])
        world.hurt()
        state.drain(world)
        skill = self.choose(state)
        world.st.update(dimension="the_nether")
        state.set_status(world.status())
        self.assertNotIn("in_wall", [h["kind"] for h in Safety().hazards(state)])
        self.assertFalse(skill.can_start(state))

    def test_death_event_clears_old_hurt_even_if_status_already_observed_death(self):
        world, _, state = self.setup_tunnel()
        world.hurt(t=1000)
        world.hits.append({"seq": 2, "t": 1100, "type": "death"})
        world.st["last_death"] = {"t": 1100}
        state.set_status(world.status())
        state.drain(world)
        self.assertNotIn("in_wall", [h["kind"] for h in Safety().hazards(state)])
