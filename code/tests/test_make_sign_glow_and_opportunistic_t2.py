"""C-154: direct taming opportunities at skill boundaries."""
import unittest

from mcagent.loop.goals import GOAL_MAP, survival_readiness_multiplier
from mcagent.loop.policy import CampaignPlanner
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_stage2_overworld import OverworldTestWorld, _flat_floor


_TAME = GOAL_MAP["tame_an_animal"]
_LEDGER = tuple(GOAL_MAP[gid] for gid in ("prep_wood", "prep_wooden_pickaxe", "mine_stone", _TAME.id))


class OpportunisticT2Tests(unittest.TestCase):
    def test_boost_applies_to_direct_taming_not_its_prerequisites(self):
        wood = GOAL_MAP["prep_wood"]
        sign = GOAL_MAP["make_sign_glow"]
        for item, species, multiplier in (("bone", "wolf", 3.5), ("cod", "cat", 3.5), ("salmon", "cat", 3.5),
                                          ("bone_meal", "wolf", 1.0), ("cooked_cod", "cat", 1.0),
                                          ("glow_ink_sac", "cat", 1.0)):
            with self.subTest(item=item):
                _, state = OverworldTestWorld(items={item: 1}).session()
                self.assertEqual(survival_readiness_multiplier(_TAME, _TAME, state, ()), 1.0)
                memo_for(state).record_objective_entities(state.world_scope(), [
                    {"id": 33, "name": species, "pos": [2.5, 64, 0.5]},
                ])
                self.assertEqual(survival_readiness_multiplier(_TAME, _TAME, state, ()), multiplier)
                self.assertEqual(survival_readiness_multiplier(wood, _TAME, state, ()), 1.0)
                self.assertEqual(survival_readiness_multiplier(sign, sign, state, ()), 1.0)

    def test_confirmed_pickup_switches_from_mining_and_tames_matching_animal(self):
        for item, species in (("bone", "wolf"), ("cod", "cat"), ("salmon", "cat")):
            with self.subTest(item=item):
                animal = {"id": 33, "name": species, "pos": [2.5, 64.0, 0.5]}
                world = OverworldTestWorld(blocks=_flat_floor(), items={"iron_pickaxe": 1}, entities=[animal])
                ex, state = world.session()
                telemetry = []
                now = 0.0
                planner = CampaignPlanner(strategy="rule", ledger=_LEDGER, clock=lambda: now,
                                          review_interval_s=600.0, on_objective_telemetry=telemetry.append)
                self.assertEqual(planner.select(state, []).objective.goal_id, "mine_stone")

                world.items[item] = 1
                state.set_inventory(world.inventory())
                state.invalidate_inventory()
                now = 2.0
                self.assertEqual(planner.select(state, []).objective.goal_id, "mine_stone")

                state.set_inventory(world.inventory())
                memo_for(state).record_objective_entities(state.world_scope(), [animal])
                now = 3.0
                decision = planner.select(state, [])
                self.assertEqual(decision.objective.goal_id, _TAME.id)
                self.assertEqual(decision.objective_trigger, "t2_inventory_opportunity")
                self.assertEqual(telemetry[-1]["trigger"], "t2_inventory_opportunity")
                self.assertEqual(telemetry[-1]["replaced_goal_id"], "mine_stone")
                self.assertIsNone(planner.select(state, []).objective_trigger)
                drive(decision.skill, ex, state)
                self.assertTrue(animal["tamed"])

    def test_ink_pickup_does_not_preempt_mining(self):
        world = OverworldTestWorld(items={"stone_pickaxe": 1})
        _, state = world.session()
        planner = CampaignPlanner(strategy="rule", ledger=(*_LEDGER, GOAL_MAP["make_sign_glow"]),
                                  clock=lambda: 0.0, review_interval_s=600.0)
        self.assertEqual(planner.select(state, []).objective.goal_id, "mine_stone")
        world.items["glow_ink_sac"] = 1
        state.set_inventory(world.inventory())
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, "mine_stone")
        self.assertIsNone(decision.objective_trigger)
