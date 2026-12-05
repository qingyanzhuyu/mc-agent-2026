"""Fall projection and safety preemption regression tests."""
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from mcagent.client import ApiError
from mcagent.runtime import Executor, RuntimeConfig, SafetyMonitor, State


class FallClient:
    def __init__(self):
        self.st = {"ready": True, "alive": True, "on_ground": True, "health": 20, "food": 20,
                   "dimension": "overworld", "pos": [0.5, 64, 0.5]}
        self.blocks = {}
        self.block_calls = []
        self.stops = 0

    def status(self):
        return dict(self.st)

    def events(self, *, since, **_):
        return {"events": [], "last_seq": since}

    def get_block(self, pos, *, use_cache):
        cell = tuple(pos)
        self.block_calls.append(cell)
        block = self.blocks.get(cell, {"name": "air"})
        if isinstance(block, ApiError):
            raise block
        return block

    def stop(self):
        self.stops += 1
        return {}


class FallSupportTests(unittest.TestCase):
    def setUp(self):
        self.client = FallClient()
        self.state = State(RuntimeConfig())
        self.log = Mock()
        self.monitor = SafetyMonitor(self.client, self.state, Executor(self.client, self.state, log=self.log))

    def observe(self, y, *, grounded=False, vy=-1, **fields):
        self.client.st.update(pos=[0.5, y, 0.5], on_ground=grounded, **fields)
        if vy is None:
            self.client.st.pop("velocity", None)
        else:
            self.client.st["velocity"] = [0, vy, 0]
        return self.monitor.tick(force_status=True)

    def floor(self, y, name="stone", **properties):
        self.client.blocks[0, y, 0] = {"name": "minecraft:" + name, "properties": properties}

    def assert_risk(self, hazard):
        self.assertEqual(hazard["kind"], "void_risk")
        self.assertEqual(self.client.stops, 1)

    def test_six_block_fall_from_full_health_marks_once_per_fall(self):
        self.floor(57)
        with patch("mcagent.runtime.card_hit") as hit:
            self.assertIsNone(self.observe(64, grounded=True, vy=0))
            self.assertIsNone(self.observe(63))
            self.assertEqual(self.state.support["fall_landing"]["drop"], 6)
            self.assertEqual(self.state.support["fall_landing"]["health_after"], 17)
            self.assertIsNone(self.observe(62))
            self.monitor._check_support()  # Cached status within the same fall.
            self.assertIsNone(self.observe(58, grounded=True, vy=0, health=17))
            self.assertIsNone(self.observe(64, grounded=True, vy=0, health=20))
            self.assertIsNone(self.observe(63))
        self.assertEqual(self.client.stops, 0)
        self.assertEqual(sum(call.args[0] == "C-1342" for call in hit.call_args_list), 2)
        self.assertEqual(self.log.call_count, 2)

    def test_shallow_stone_landings_do_not_preempt_at_five_hp(self):
        for drop in (0, 1, 3):
            with self.subTest(drop=drop):
                self.floor(63 - drop)
                self.observe(64, grounded=True, vy=0, health=5)
                self.observe(64)
                landing = self.state.support["fall_landing"]
                self.assertEqual((landing["drop"], landing["damage"]), (drop, 0))
                self.assertNotIn("risk", self.state.support)
                self.assertEqual(self.client.stops, 0)
                self.client.blocks.clear()

    def test_damaging_shallow_fall_leaving_three_hp_logs_once_without_stopping(self):
        self.floor(59)
        self.observe(64, grounded=True, vy=0, health=4)
        self.observe(63)
        self.observe(62)
        self.assertEqual(self.state.support["fall_landing"]["health_after"], 3)
        self.assertEqual(self.client.stops, 0)
        self.log.assert_called_once()
        self.assertIn("落地后血量 3", self.log.call_args.args[0])
        self.assertIn("不抢占", self.log.call_args.args[0])

    def test_thirty_block_fall_preempts_even_with_verified_stone(self):
        self.state.config = replace(self.state.config, void_fall_probe_depth=32)
        self.monitor = SafetyMonitor(self.client, self.state, self.monitor.executor)
        self.floor(33)
        self.assert_risk(self.observe(64, health=20))
        landing = self.state.support["fall_landing"]
        self.assertEqual((landing["drop"], landing["health_after"]), (30, -7))

    def test_twenty_five_block_fall_without_a_landing_in_the_probe_preempts(self):
        self.floor(38)
        self.assert_risk(self.observe(64))
        self.assertEqual(self.client.block_calls, [(0, y, 0) for y in range(63, 47, -1)])

    def test_lava_preempts_before_scanning_its_floor(self):
        self.floor(58, "flowing_lava")
        self.floor(57)
        self.assert_risk(self.observe(64))
        self.assertIn("岩浆", self.state.support["risk"])
        self.assertEqual(self.client.block_calls[-1], (0, 58, 0))

    def test_guarded_fall_into_lava_underfoot_is_still_urgent(self):
        self.state.set_risk_context(void_guard=True)
        self.floor(63, "lava")
        self.assert_risk(self.observe(64, health=5))
        self.assertIn("岩浆", self.state.support["risk"])
        self.assertEqual(self.client.block_calls, [(0, 63, 0)])

    def test_guarded_drop_with_verified_safe_footing_does_not_stop(self):
        self.state.set_risk_context(void_guard=True)
        self.floor(57)
        self.assertIsNone(self.observe(64))
        self.assertEqual(self.client.stops, 0)

    def test_guarded_fall_into_powder_snow_is_cushioned_even_with_boots_in_bag(self):
        self.state.set_risk_context(void_guard=True)
        self.state.set_inventory({"items": [{"name": "leather_boots", "count": 1}]})
        self.floor(57, "powder_snow")
        hazard = self.observe(64, health=5)
        self.assertEqual(hazard["kind"], "heal")
        landing = self.state.support["fall_landing"]
        self.assertEqual((landing["name"], landing["drop"], landing["damage"], landing["health_after"]),
                         ("powder_snow", 6, 0, 5))
        self.assertEqual(self.client.stops, 0)

    def test_equipped_leather_boots_allow_shallow_powder_snow_landing(self):
        self.state.set_inventory({"armor": {"feet": {"name": "leather_boots", "count": 1}}})
        self.floor(61, "powder_snow")
        hazard = self.observe(64.5, health=5)
        self.assertEqual(hazard["kind"], "heal")
        landing = self.state.support["fall_landing"]
        self.assertEqual((landing["drop"], landing["damage"]), (2.5, 0))
        self.assertEqual(self.client.stops, 0)

    def test_powder_snow_does_not_mask_lava_in_adjacent_footprint(self):
        self.floor(63, "powder_snow")
        self.client.blocks[1, 63, 0] = {"name": "lava"}
        self.client.st.update(pos=[0.95, 64, 0.5], on_ground=False, velocity=[0, -1, 0])
        self.assert_risk(self.monitor.tick(force_status=True))
        self.assertIn("岩浆", self.state.support["risk"])

    def test_water_below_solid_ceiling_does_not_count_as_safe_landing(self):
        self.floor(63, "water")
        self.floor(65)
        self.assert_risk(self.observe(64))
        self.assertIn("净空", self.state.support["risk"])

    def test_six_block_fall_at_five_hp_preempts_even_with_verified_stone(self):
        self.floor(57)
        with patch("mcagent.runtime.card_hit") as hit:
            self.assert_risk(self.observe(64, health=5))
        self.assertEqual(self.state.support["fall_landing"]["health_after"], 2)
        self.assertNotIn("C-1342", [call.args[0] for call in hit.call_args_list])

    def test_no_velocity_keeps_earlier_drop_and_checks_immediate_support(self):
        self.assertIsNone(self.observe(64, grounded=True, vy=None))
        self.floor(39)
        self.assert_risk(self.observe(40.5, vy=None))
        self.assertLess(self.state.support["fall_landing"]["health_after"], 0)
        self.assertEqual(self.client.block_calls, [(0, 40, 0), (0, 39, 0)])

    def test_projected_eight_hp_is_enough(self):
        self.floor(48)
        self.assertIsNone(self.observe(64))
        self.assertEqual(self.state.support["fall_landing"]["health_after"], 8)
        self.assertEqual(self.client.stops, 0)

    def test_probe_depth_is_configurable(self):
        with patch.dict("os.environ", {"MC_VOID_FALL_PROBE_DEPTH": "5"}):
            cfg = RuntimeConfig.load()
        self.assertEqual(cfg.void_fall_probe_depth, 5)
        self.state.config = replace(RuntimeConfig(), void_fall_probe_depth=cfg.void_fall_probe_depth)
        self.monitor = SafetyMonitor(self.client, self.state, self.monitor.executor)
        self.floor(58)
        self.assert_risk(self.observe(64))
        self.assertEqual(self.client.block_calls[-1], (0, 59, 0))

    def test_void_air_is_not_transparent_to_landing_verification(self):
        self.floor(60, "void_air")
        self.floor(59)
        self.assert_risk(self.observe(64))
        self.assertIn("void_air", self.state.support["risk"])
        self.assertEqual(self.client.block_calls[-1], (0, 60, 0))

    def test_waterlogged_roof_is_not_a_safe_landing(self):
        self.floor(57, "stone_slab", type="top", waterlogged=True)
        self.assert_risk(self.observe(64))
        self.assertNotIn("fall_landing", self.state.support)

    def test_unloaded_low_is_urgent_without_trusting_a_deeper_block(self):
        self.client.blocks[0, 5, 0] = ApiError("not_loaded")
        self.floor(4)
        self.assert_risk(self.observe(8))
        self.assertEqual(self.client.block_calls[-1], (0, 5, 0))

    def test_world_change_does_not_inherit_an_unrelated_drop(self):
        self.assertIsNone(self.observe(100, grounded=True, vy=0))
        self.floor(57)
        self.assertIsNone(self.observe(64, dimension="the_nether"))
        self.assertEqual(self.state.support["fall_landing"]["drop"], 6)
        self.assertEqual(self.client.stops, 0)
