"""Sustained sniper duel against observed skeletons, through the real Executor."""
import math
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.t2_overworld import SniperDuel
from mcagent.skills.testing import drive
from test_stage2_overworld import OverworldTestWorld, _flat_floor

_ADV = "minecraft:adventure/sniper_duel"


class SniperWorld(OverworldTestWorld):
    def __init__(self, *, distance=52, weapon="bow", arrows=8, hit=7, on_flight=None):
        self.target = {"id": 7, "name": "skeleton", "type": "hostile",
                       "pos": [distance + 0.5, 64.0, 0.5], "health": 20}
        super().__init__(blocks=_flat_floor(-14, 4, -2, 2), items={weapon: 1, "arrow": arrows},
                         entities=[self.target])
        self.hit = hit
        self.on_flight = on_flight
        self.pending = False
        self.shots = []

    def shoot(self, entity_id=None, pos=None, weapon="bow", charge_ms=1100, *, stop_on=None):
        self.shots.append((entity_id, weapon, charge_ms, stop_on,
                           math.hypot(self.st["pos"][0] - self.target["pos"][0],
                                      self.st["pos"][2] - self.target["pos"][2])))
        self.pending = True
        return {**super().shoot(entity_id, pos, weapon, charge_ms, stop_on=stop_on),
                "aim": {"flight_ticks": 30}}

    def advance_flight(self, _seconds):
        if self.pending:
            self.pending = False
            self.target["health"] -= self.hit
            if self.on_flight:
                self.on_flight(self)

    def execute(self, skill, ex, state):
        with patch("mcagent.skills.t2_overworld.time.sleep", side_effect=self.advance_flight):
            return drive(skill, ex, state)


class SniperDuelTests(unittest.TestCase):
    def test_three_shots_with_pullback_when_skeleton_moves_closer(self):
        def approach(world):
            if len(world.shots) == 1:
                world.target["pos"][0] -= 3

        world = SniperWorld(distance=52, weapon="crossbow", arrows=4, on_flight=approach)
        ex, state = world.session()
        skill = SniperDuel()
        with patch("mcagent.skills.t2_overworld.card_hit") as hit:
            world.execute(skill, ex, state)
        self.assertEqual(ex.acts, ["shoot", "move_to", "shoot", "shoot"])
        self.assertEqual([s[:4] for s in world.shots], [(7, "crossbow", 1100, ("hurt", "death"))] * 3)
        self.assertTrue(all(51 <= s[4] <= 60 for s in world.shots))
        self.assertLessEqual(world.target["health"], 0)
        self.assertEqual(skill.verify_done(state, {"arrow": 4}), "")
        self.assertTrue(any(call.args[0] == "C-614" for call in hit.call_args_list))

    def test_pulls_back_before_first_shot_and_stops_on_server_progress(self):
        world = SniperWorld(distance=46, on_flight=lambda w: w.adv_completed.add(_ADV))
        ex, state = world.session()
        world.execute(SniperDuel(), ex, state)
        self.assertEqual(ex.acts, ["move_to", "shoot"])
        self.assertGreaterEqual(world.shots[0][4], 51)
        self.assertGreater(world.target["health"], 0)

    def test_stops_after_hurt_or_nearby_hostile(self):
        for status in ({"health": 19}, {"nearest_hostile": {"id": 8, "name": "zombie", "dist": 12}}):
            with self.subTest(status=status):
                world = SniperWorld(on_flight=lambda w: w.st.update(status))
                ex, state = world.session()
                skill = SniperDuel()
                with self.assertRaisesRegex(Replan, "受伤|近敌"):
                    world.execute(skill, ex, state)
                self.assertEqual(ex.acts, ["shoot"])
                self.assertNotEqual(skill.verify_done(state, {"arrow": 8}), "")

    def test_stops_when_ammo_or_shot_budget_runs_out_without_a_kill(self):
        for arrows, shots in ((4, 4), (8, 6)):
            with self.subTest(arrows=arrows):
                world = SniperWorld(arrows=arrows, hit=0)
                ex, state = world.session()
                skill = SniperDuel()
                with self.assertRaisesRegex(Replan, "未确认|没有.*箭矢"):
                    world.execute(skill, ex, state)
                self.assertEqual(ex.acts, ["shoot"] * shots)
                self.assertNotEqual(skill.verify_done(state, {"arrow": arrows}), "")

    def test_disappearance_without_server_progress_is_not_a_kill(self):
        world = SniperWorld(on_flight=lambda w: w.entities.clear())
        ex, state = world.session()
        skill = SniperDuel()
        with self.assertRaisesRegex(Replan, "未确认.*击杀"):
            world.execute(skill, ex, state)
        self.assertEqual(ex.acts, ["shoot"])
        self.assertNotEqual(skill.verify_done(state, {"arrow": 8}), "")

    def test_blocked_lane_or_absent_skeleton_never_shoots(self):
        world = SniperWorld()
        world.blocks[(10, 65, 0)] = "stone"
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "射线"):
            world.execute(SniperDuel(), ex, state)
        self.assertEqual(ex.acts, [])

        world.entities.clear()
        with self.assertRaises(EnvBlocked):
            world.execute(SniperDuel(), ex, state)
        self.assertEqual(ex.acts, [])
