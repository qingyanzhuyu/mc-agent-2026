"""An airborne stair lip must not dispatch world edits until stable footing is verified."""
from collections import deque
import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base as skill_base
from mcagent.skills.night_shelter import NightShelter, NightShelterSiteBlocked
from mcagent.skills.testing import drive
from tests.test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain


class StairLipWorld(_ShelterGridWorld):
    def __init__(self, ys=(83.9, 84.0) * 5, *, landing="grounded", support=True):
        blocks = {(x, y + 20, z): name for (x, y, z), name in _flat_terrain().items()}
        # One lower tread beneath the lip, one just-cleared higher tread behind it.
        for x, z in ((0, 0), (1, 0), (0, 1), (0, -1)):
            del blocks[x, 83, z]
        if not support:
            del blocks[0, 82, 0]
        super().__init__(blocks=blocks, pos=(0.4, 83.9, 0.5), items={"dirt": 4}, tod_seq=[18000])
        self.st.update(on_ground=False, health=12.0)
        self.ys = deque(ys)
        self.landing = landing
        self.read_support_after_move = False
        self.dig_stances = []

    def status(self, timeout=10):
        if self.ys:
            self.st["pos"][1] = self.ys.popleft()
        return super().status(timeout)

    def control(self, *, yaw, **keys):
        self.ys.clear()
        x, _, z = self.st["pos"]
        if self.landing != "stalled":
            pos = [x - 0.9 * math.sin(yaw), 84.0, z - 0.9 * math.cos(yaw)]
            self.st.update(pos=pos, on_ground=self.landing != "airborne")
            if self.landing == "hurt":
                self.st["health"] -= 3
            if self.landing == "floor_gone":
                fx, fy, fz = map(math.floor, pos)
                self.blocks.pop((fx, fy - 1, fz))
        result = {"pos": list(self.st["pos"]), "on_ground": self.st["on_ground"]}
        self.calls.append(("control", {**keys, **result, "yaw": yaw}))
        return result

    def get_blocks_batch(self, positions, *, max_workers=8, use_cache=True):
        if self.calls and self.calls[-1][0] == "control" and (-1, 83, 0) in positions:
            self.read_support_after_move |= not use_cache
        return super().get_blocks_batch(positions, max_workers=max_workers, use_cache=use_cache)

    def dig(self, pos, collect=True, *, stop_on=None):
        self.dig_stances.append((tuple(self.st["pos"]), self.st["on_ground"], self.read_support_after_move))
        return super().dig(pos, collect=collect, stop_on=stop_on)


def through_first_placement(skill, ex, state):
    with_placement = skill.run(ex, state)
    try:
        for step in with_placement:
            yield step
            if step["op"] == "place":
                break
    finally:
        with_placement.close()


class ShelterEntryTests(unittest.TestCase):
    def setUp(self):
        self.sleep = patch("mcagent.skills.night_shelter.time.sleep")
        self.sleep.start()
        self.addCleanup(self.sleep.stop)
        self.cooldowns = patch.object(skill_base, "_COOLDOWN", {})
        self.cooldowns.start()
        self.addCleanup(self.cooldowns.stop)

    def test_one_short_move_then_fresh_ground_check_before_digging(self):
        world = StairLipWorld()
        ex, state = world.session()
        drive(through_first_placement(NightShelter(), ex, state), ex)
        controls = [args for op, args in world.calls if op == "control"]
        self.assertEqual(len(controls), 1)
        self.assertFalse(controls[0]["sprint"])
        self.assertEqual(controls[0]["stop_on"], ("hurt", "death"))
        self.assertEqual(tuple(map(math.floor, controls[0]["pos"])), (-1, 84, 0))
        self.assertLessEqual(math.dist((0.4, 83.9, 0.5), controls[0]["pos"]), 1)
        self.assertNotIn("move_to", ex.acts)
        pos, on_ground, fresh_floor = world.dig_stances[0]
        self.assertEqual(tuple(map(math.floor, pos)), (-1, 84, 0))
        self.assertTrue(on_ground and fresh_floor)
        self.assertEqual(ex.acts[-1], "place")

    def test_movement_or_safety_failure_holds_without_ordinary_work(self):
        for landing in ("stalled", "airborne", "hurt"):
            with self.subTest(landing=landing):
                world = StairLipWorld(landing=landing)
                ex, state = world.session()
                planner = CampaignPlanner(strategy="rule", min_verified="offline")
                with self.assertRaises(Replan):
                    drive(NightShelter(), ex, state)
                # Even a healthy/fully equipped bot must not switch to ordinary work at this lip.
                world.st["health"] = 20
                world.items.update(stone_pickaxe=1, shield=1, stone_sword=1)
                state.set_inventory(world.inventory())
                for _ in range(3):
                    state.refresh_status(world, max_age_s=0)
                    self.assertIsNone(planner.select(state, []).skill)
                self.assertEqual(ex.acts, ["control"])

    def test_grounded_after_short_move_with_floor_gone_relocates_without_digging(self):
        world = StairLipWorld(landing="floor_gone")
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule", min_verified="offline")
        shelter = NightShelter()

        with self.assertRaises(NightShelterSiteBlocked) as blocked:
            drive(shelter, ex, state)
        self.assertEqual(blocked.exception.floor, "air")
        self.assertEqual(ex.acts, ["control"])
        planner.record_environment_block(shelter, blocked.exception, state)

        decision = planner.select(state, [])
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))

    def test_fall_unsupported_corridor_and_hurt_during_settle_do_not_move(self):
        for case in ("fall", "fall_velocity", "unsupported", "liquid", "hurt"):
            with self.subTest(case=case):
                ys = ((84.0, 83.96, 83.92, 83.88, 83.84, 83.8, 83.76, 83.72)
                      if case == "fall" else (83.9, 84.0) * 5)
                world = StairLipWorld(ys, support=case != "unsupported")
                if case == "fall_velocity":
                    world.st["velocity"] = [0, -5, 0]
                if case == "liquid":
                    world.blocks[-1, 85, 0] = "water"
                ex, state = world.session()
                if case == "hurt":
                    observe = world.status

                    def hurt_on_poll():
                        if len(world.ys) == 7:
                            world.st["health"] -= 3
                        return observe()

                    observe_patch = patch.object(world, "status", side_effect=hurt_on_poll)
                    observe_patch.start()
                    self.addCleanup(observe_patch.stop)
                with self.assertRaises(Replan):
                    drive(NightShelter(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_airborne_hold_does_not_expire_and_near_enemy_uses_safety(self):
        world = StairLipWorld(landing="stalled")
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule", min_verified="offline")
        with patch("mcagent.skills.night_shelter.time.monotonic") as clock:
            clock.return_value = 100
            skill = planner.select(state, []).skill
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
            planner.record_environment_block(skill, blocked.exception, state)
            clock.return_value = 131
            world.ys = deque((83.9, 84.0) * 5)
            state.refresh_status(world, max_age_s=0)
            self.assertEqual(planner.select(state, []).idle_wake_on, "night_shelter_landing")
            self.assertEqual(ex.acts, ["control"])
            world.st["nearest_hostile"] = {"name": "zombie", "dist": 2.0}
            state.refresh_status(world, max_age_s=0)
            escape = planner.select(state, [])
            self.assertTrue(escape.safety_escape)
            self.assertEqual(escape.skill.name, "emergency_escape")

    def test_hurt_after_landing_at_preflight_handoff_stops_before_edits(self):
        world = StairLipWorld()
        ex, state = world.session()

        def hit_after_preflight():
            for step in NightShelter().run(ex, state):
                if step["op"] == "shelter_landing":
                    world.st["health"] -= 3
                yield step

        with self.assertRaisesRegex(Replan, "避难预检后未确认安全站位"):
            drive(hit_after_preflight(), ex)
        self.assertEqual(ex.acts, ["control"])

    def test_respawn_waits_then_releases_old_lip_hold_on_new_life(self):
        world = StairLipWorld(landing="stalled")
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule", min_verified="offline")
        with self.assertRaises(Replan):
            drive(NightShelter(), ex, state)
        state.set_status({**world.st, "alive": False})
        world.ys = deque((83.9, 84.0) * 5)
        state.refresh_status(world, max_age_s=0)
        # Same coordinates, different life: wait on settle, not the previous lip's hold.
        self.assertIsInstance(planner.select(state, []).skill, NightShelter)
        with self.assertRaisesRegex(Replan, "未确认避难前已经落地"):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, ["control"])
        world.ys.clear()
        world.st.update(pos=[-0.5, 84.0, 0.5], on_ground=True)
        drive(through_first_placement(NightShelter(), ex, state), ex)
        self.assertEqual(ex.acts.count("control"), 1)
        self.assertIn("place", ex.acts)
