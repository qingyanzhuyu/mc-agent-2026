"""Sustained sniper duel against observed skeletons, through the real Executor."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.t2_overworld import SniperDuel
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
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


class SniperOpportunityTests(unittest.TestCase):
    @staticmethod
    def offered(state):
        menu, _ = collect_objective_candidates(state, focus_goals=("sniper_duel",))
        return {candidate.goal_id for candidate in menu}

    def test_recent_live_skeleton_opens_direct_step_without_shoot_arrow(self):
        world = SniperWorld()
        world.st["is_day"] = True
        _, state = world.session()
        memo = memo_for(state)
        now = 10.0
        with patch.object(memo, "_clock", side_effect=lambda: now):
            for mob in (
                {**world.target, "name": "stray"},
                {**world.target, "health": 0},
                {**world.target, "pos": [61, 64, 0.5]},
            ):
                memo.record_objective_entities(state.world_scope(), [mob])
                self.assertEqual(self.offered(state), set())
            memo.record_objective_entities(state.world_scope(), [world.target])
            self.assertEqual(self.offered(state), {"sniper_duel"})
            steps = rank_actionable_goals(state, (GOAL_MAP["sniper_duel"], GOAL_MAP["shoot_arrow"]))
            sniper = next(step for step in steps if step.root_goal.id == "sniper_duel")
            self.assertEqual(sniper.step_goal.id, sniper.root_goal.id)
            state.set_status({**state.st, "nearest_hostile": {"name": "zombie", "dist": 5}})
            self.assertEqual(self.offered(state), set())
            state.set_status({**state.st, "nearest_hostile": None})
            now += 13.0
            self.assertEqual(self.offered(state), set())

    def test_no_sniper_without_a_weapon_route_or_enough_arrows(self):
        for weapon, arrows in (("stick", 8), ("bow", 0), ("bow", 3)):
            with self.subTest(weapon=weapon, arrows=arrows):
                world = SniperWorld(weapon=weapon, arrows=arrows)
                _, state = world.session()
                memo_for(state).record_objective_entities(state.world_scope(), [world.target])
                self.assertEqual(self.offered(state), set())
                self.assertEqual(rank_actionable_goals(state, (GOAL_MAP["sniper_duel"],)), [])

    def test_crossbow_or_bow_ingredients_can_open_sniper_with_a_witnessed_target(self):
        for kit in ({"crossbow": 1}, {"string": 3, "stick": 3, "crafting_table": 1}):
            with self.subTest(kit=kit):
                world = SniperWorld(weapon="stick")
                world.items.update(kit)
                _, state = world.session()
                memo_for(state).record_objective_entities(state.world_scope(), [world.target])
                self.assertEqual(self.offered(state), {"sniper_duel"})

    def test_sighting_does_not_open_sniper_in_a_recorded_mine(self):
        world = SniperWorld()
        world.st["is_day"] = True
        _, state = world.session()
        memo = memo_for(state)
        memo.record_objective_entities(state.world_scope(), [world.target])
        self.assertEqual(self.offered(state), {"sniper_duel"})
        memo.set_mine_shaft((-1, 65, 0), lowest_pos=(0, 64, 0), route=((-1, 65, 0), (0, 64, 0)))
        self.assertEqual(self.offered(state), set())

    def test_night_without_skeleton_requires_observed_open_ground(self):
        world = SniperWorld()
        world.st.update(is_day=False, time_of_day=14000, nearest_hostile=None)
        world.items.update(iron_sword=1, shield=1)
        _, state = world.session()
        self.assertEqual(self.offered(state), set())
        cache = voxel_cache_for(state)
        dim = "overworld"
        for cell in [(0, y, 0) for y in range(66, 85)] + [(x, y, 0) for x in range(3) for y in range(63, 66)]:
            cache.get_block(world, cell, dimension=dim)
        self.assertEqual(self.offered(state), {"sniper_duel"})
        world.blocks[(0, 66, 0)] = "stone"
        cache.invalidate((0, 66, 0), dimension=dim)
        cache.get_block(world, (0, 66, 0), dimension=dim)
        self.assertEqual(self.offered(state), set())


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

    def test_never_fires_at_distance_that_expired_during_lane_check(self):
        world = SniperWorld()
        ex, state = world.session()
        read_block = world.get_block

        def read_during_aim(pos):
            if tuple(pos) == (16, 65, 0):
                world.target["pos"] = [49.5, 64.0, 0.5]
            return read_block(pos)

        with patch.object(world, "get_block", side_effect=read_during_aim):
            with self.assertRaisesRegex(Replan, "射距"):
                world.execute(SniperDuel(), ex, state)
        self.assertEqual(ex.acts, [])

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
