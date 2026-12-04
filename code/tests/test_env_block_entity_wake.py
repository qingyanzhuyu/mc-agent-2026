"""Missing encounter and worksite evidence through skill failures and planner wake."""
import unittest
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills import make
from mcagent.skills.field import scan_entities
from mcagent.skills.observations import observe_block
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_combat import CombatWorld, mob
from test_survival import FIRST, SECOND, FIELD, WATER, SurvivalWorld, blocks, chicken, entities, progress


class ObservationWakeTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.planner = RulePlanner(clock=lambda: self.now)

    def run_blocked_skill(self, name, ex, state, **args):
        skill = make(name, args)
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        self.planner.record_environment_block(skill, caught.exception, state)
        return skill.goal

    def blocked(self, world, state, key):
        before = len(world.calls)
        self.planner.refresh_environment_blocks(state)
        self.assertEqual(len(world.calls), before, "an environment wake must not make API calls")
        return self.planner.environment_block(key) is not None

    def see(self, world, ex, state, *rows, types=None):
        world.queue("get_entities", entities(*rows))
        scan_entities(ex, state, types=types)

    def cache_column(self, ex, x, z, *, top=65):
        for y in range(63, top + 1):
            observe_block(ex, (x, y, z), force=True)

    def test_pair_requires_two_eligible_distinct_nearby_animals_in_one_fresh_scan(self):
        world = SurvivalWorld({"wheat_seeds": 3}, is_day=True, time_of_day=6000)
        ex, state = world.session()
        self.see(world, ex, state, FIRST, SECOND)
        memo_for(state).mark_unreachable((1, 64, 0), category="landmark", cooldown_s=600)
        world.queue("advancements", progress())
        world.queue("get_entities", entities())
        key = self.run_blocked_skill("breed_animal", ex, state)
        world.st["pos"] = [40.5, 64, 0.5]
        state.set_status(world.status())
        state.set_inventory({"items": [{"name": "wheat", "count": 4}]})
        self.now += 1000
        self.assertTrue(self.blocked(world, state, key))
        world.st["pos"] = [0.5, 64, 0.5]
        state.set_status(world.status())
        state.set_inventory(world.inventory())
        self.cache_column(ex, 0, 0)
        for other in (FIRST, chicken(12, (2.5, 64, 0.5), baby=True),
                      {**SECOND, "name": "cow"}, {**SECOND, "pos": [33.5, 64, 0.5]}):
            with self.subTest(other=other):
                self.see(world, ex, state, FIRST, other)
                self.assertTrue(self.blocked(world, state, key))
        world.st["dimension"] = "the_nether"
        self.see(world, ex, state, FIRST, SECOND)
        world.st["dimension"] = "overworld"
        state.set_status(world.status())
        self.assertTrue(self.blocked(world, state, key))
        self.see(world, ex, state, FIRST, {**SECOND, "pos": [17.5, 64, 0.5]})
        self.assertFalse(self.blocked(world, state, key))

    def test_second_miss_stays_blocked_without_evidence_but_positive_wakes_immediately(self):
        world = SurvivalWorld({"wheat_seeds": 3}, is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo_for(state).mark_unreachable((1, 64, 0), category="landmark", cooldown_s=600)
        for miss in range(2):
            world.queue("advancements", progress())
            world.queue("get_entities", entities())
            key = self.run_blocked_skill("breed_animal", ex, state)
            world.st["pos"] = [48.5, 64, 0.5]
            state.set_status(world.status())
            self.now += 599 if miss else 30
            self.assertTrue(self.blocked(world, state, key))
            world.st["pos"] = [0.5, 64, 0.5]
            state.set_status(world.status())
            self.cache_column(ex, 0, 0)
            self.see(world, ex, state, FIRST, SECOND)
            self.assertFalse(self.blocked(world, state, key), f"positive sighting after miss {miss + 1}")

    def test_hostile_requires_matching_isolated_enemy_with_a_verified_retreat(self):
        world = CombatWorld({"stone_sword": 1, "shield": 1})
        world.st["is_day"] = True
        ex, state = world.session()
        key = self.run_blocked_skill("hunt_mob", ex, state)
        spider = mob("spider")
        self.see(world, ex, state, spider, types="spider")
        self.assertTrue(self.blocked(world, state, key), "species-only scan does not establish isolation")
        self.see(world, ex, state, spider)
        self.assertTrue(self.blocked(world, state, key), "unknown retreat does not establish safety")
        for x in range(-3, 1):
            self.cache_column(ex, x, 0)
        self.see(world, ex, state, spider, mob("creeper", identifier=92, pos=(7.5, 64, 0.5)))
        self.assertTrue(self.blocked(world, state, key))
        self.see(world, ex, state, spider)
        self.assertFalse(self.blocked(world, state, key))

    def test_planting_needs_new_usable_soil_not_just_a_new_chunk(self):
        world = SurvivalWorld({"wheat_seeds": 1})
        ex, state = world.session()
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks())
        key = self.run_blocked_skill("plant_seed", ex, state)
        world.st["pos"] = [48.5, 64, 0.5]
        state.set_status(world.status())
        self.assertTrue(self.blocked(world, state, key))
        world.st["pos"] = [0.5, 64, 0.5]
        state.set_status(world.status())
        world.blocks[FIELD] = "farmland"
        world.blocks[(2, 64, 0)] = "stone"
        self.cache_column(ex, 0, 0)
        self.cache_column(ex, 2, 0)
        self.assertTrue(self.blocked(world, state, key))
        world.blocks.pop((2, 64, 0))
        observe_block(ex, (1, 65, 0), force=True)
        observe_block(ex, (1, 64, 0), force=True)
        observe_block(ex, (2, 64, 0), force=True)
        self.assertFalse(self.blocked(world, state, key))

    def test_fishing_water_with_observed_obstruction_does_not_wake(self):
        world = SurvivalWorld({"fishing_rod": 1})
        ex, state = world.session()
        world.queue("advancements", progress())
        world.queue("find_blocks", blocks())
        key = self.run_blocked_skill("catch_fish", ex, state)
        world.blocks[WATER] = "water"
        world.blocks[(2, 68, 0)] = "stone"
        for x in range(3):
            self.cache_column(ex, x, 0, top=71)
        self.assertTrue(self.blocked(world, state, key))
        world.blocks.pop((2, 68, 0))
        observe_block(ex, (2, 68, 0), force=True)
        self.assertFalse(self.blocked(world, state, key))

    def test_roadside_scan_reuses_one_query_to_wake_bucket_fishing(self):
        world = CombatWorld({"water_bucket": 1})
        ex, state = world.session()
        planner = CampaignPlanner(clock=lambda: self.now, strategy="rule")
        self.planner = planner.rules
        key = self.run_blocked_skill("catch_aquatic_mob", ex, state)
        world.entities = [
            mob("salmon", pos=(2.5, 64, 0.5), category="animal"),
            mob("villager", identifier=92, pos=(4.5, 64, 0.5), category="other"),
        ]
        loop = MainLoop(world, state, ex, planner, config=LoopConfig(enable_roadside_scan=True), log=lambda _: None)
        with patch.object(world, "get_entities", wraps=world.get_entities) as observe_entities:
            self.assertIn("villager", loop._maybe_roadside_scan(force=True))
        self.assertEqual(observe_entities.call_count, 1)
        self.assertFalse(self.blocked(world, state, key))
