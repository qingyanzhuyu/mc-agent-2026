"""Offline observation and action contracts for breeding and catching tadpoles."""
from time import monotonic
import unittest
from unittest.mock import patch

from mcagent.loop.objective_opportunities import OBJECTIVE_ENTITY_TYPES
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import t3_biomes
from mcagent.skills.field import scan_blocks, scan_entities
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage2_t3_biomes import BiomeWorld


def _mob(eid, name, pos=(2.5, 64, 0.5), **fields):
    return {"id": eid, "name": name, "type": "animal", "pos": list(pos), **fields}


class FrogWorld(BiomeWorld):
    def __init__(self, *, frogs=(), slime=2):
        super().__init__(items={"water_bucket": 1, "slime_ball": slime}, entities=frogs)
        self.fed = []
        self.reject = set()
        self.lay_at = None

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if item != "slime_ball":
            return super().interact(pos, entity_id, item, stop_on=stop_on)
        self.calls.append(("interact", {"item": item, "entity_id": entity_id}))
        if entity_id not in self.reject:
            self.items[item] -= 1
            self.fed.append(entity_id)
            if len(self.fed) == 2 and self.lay_at is not None:
                self.blocks[self.lay_at] = "frogspawn"
        # A successful-looking §4.4 receipt alone is not a confirmed inventory change.
        return {"changed": True, "used": {"slime_ball": 1}}


class TadpoleSourceTests(unittest.TestCase):
    def setUp(self):
        self.now = monotonic()
        clock = patch.object(t3_biomes, "monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        # scan_entities stamps observations with time.monotonic; keep them on the same fake clock.
        wall = patch("time.monotonic", side_effect=lambda: self.now)
        wall.start()
        self.addCleanup(wall.stop)

    def ready(self, state):
        return t3_biomes.tadpole_source_ready(state, state.st, memo_for(state))

    def test_bare_swamp_and_fake_sources_are_not_enough(self):
        world = FrogWorld(slime=1)
        world.st["biome"] = "minecraft:mangrove_swamp"
        _, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("tadpole", (1, 64, 0), meta={"entity": "tadpole"})
        memo.record_landmark("frogspawn", (1, 64, 0), meta={"entity": "frogspawn"})
        memo.record_objective_entities(state.world_scope(), [
            _mob(1, "tadpole", (24.6, 64, 0.5)),
            _mob(2, "tadpole", alive=False), _mob(3, "tadpole", health=0),
            _mob(4, "frogspawn"),
        ])
        self.assertFalse(self.ready(state))
        world.items["slime_ball"] = 2
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self.assertTrue(self.ready(state))

    def test_new_local_miss_overrides_previous_roadside_entity(self):
        world = FrogWorld(slime=0)
        ex, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), [_mob(1, "tadpole")])
        self.assertTrue(self.ready(state))
        scan_entities(ex, state, "tadpole", radius=24)
        self.assertFalse(self.ready(state))

    def test_fresh_live_observation_is_local_and_scope_bound(self):
        world = FrogWorld(frogs=[_mob(1, "tadpole", (24.5, 64, 0.5))], slime=0)
        ex, state = world.session()
        scan_entities(ex, state, "tadpole", radius=24)
        self.assertTrue(self.ready(state))
        memo = memo_for(state)
        memo.mark_unreachable((24, 64, 0), error_code="route_blocked")
        self.assertFalse(self.ready(state))
        state.set_status({**world.status(), "dimension": "the_nether"})
        state.set_status(world.status())
        self.assertFalse(self.ready(state))

    def test_actual_frogspawn_block_wakes_without_bait(self):
        world = FrogWorld(slime=0)
        world.blocks[(2, 64, 0)] = "frogspawn"
        ex, state = world.session()
        self.assertFalse(self.ready(state))
        scan_blocks(ex, state, "frogspawn", radius=24)
        self.assertTrue(self.ready(state))
        with self.assertRaisesRegex(Replan, "蛙卵"):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(self.ready(state))

    def test_feeds_distinct_frogs_then_follow_observed_egg_to_hatch(self):
        world = FrogWorld(frogs=[_mob(1, "frog"), _mob(2, "frog", (2.5, 64, 1.5)),
                                _mob(3, "frog", (1.5, 64, 0.5), health=0)])
        world.lay_at = (3, 64, 0)
        ex, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), world.entities)
        skill = t3_biomes.CatchTadpole()
        self.assertTrue(self.ready(state))
        with self.assertRaisesRegex(Replan, "蛙卵"):
            drive(skill, ex, state)
        self.assertEqual(world.fed, [1, 2])
        self.assertEqual(ex.acts, ["interact", "interact"])
        self.assertEqual(state.count("slime_ball"), 0)
        self.assertTrue(skill.verify_done(state))
        self.assertFalse(self.ready(state))
        self.now += 60
        self.assertFalse(self.ready(state))
        del world.blocks[world.lay_at]
        world.entities.append(_mob(5, "tadpole"))
        memo_for(state).record_objective_entities(state.world_scope(), world.entities)
        self.assertTrue(self.ready(state))
        drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(state.count("tadpole_bucket"), 1)
        self.assertEqual(world.fed, [1, 2])

    def test_delayed_laying_never_creates_an_unobserved_spawn_source(self):
        world = FrogWorld(frogs=[_mob(1, "frog"), _mob(2, "frog", (2.5, 64, 1.5))])
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "产卵"):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(world.fed, [1, 2])
        self.now += 60
        self.assertFalse(self.ready(state))
        world.entities.append(_mob(5, "tadpole"))
        memo_for(state).record_objective_entities(state.world_scope(), world.entities)
        self.assertTrue(self.ready(state))
        drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(state.count("tadpole_bucket"), 1)

    def test_roadside_survey_records_late_laid_egg_without_any_actions_or_bait(self):
        world = FrogWorld(frogs=[_mob(1, "frog"), _mob(2, "frog", (2.5, 64, 1.5))])
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "产卵"):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(state.count("slime_ball"), 0)
        world.blocks[(3, 64, 0)] = "frogspawn"
        calls = len(world.calls)
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertEqual(len(world.calls), calls)
        self.assertFalse(self.ready(state))
        self.now += 60
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertGreater(len(world.calls), calls)
        self.assertFalse(self.ready(state))
        self.assertEqual(ex.acts, ["interact", "interact"])

        self.assertIn("tadpole", OBJECTIVE_ENTITY_TYPES)
        calls = len(world.calls)
        self.now += 45
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertGreater(len(world.calls), calls)
        self.assertFalse(self.ready(state))
        calls = len(world.calls)
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertEqual(len(world.calls), calls)

        # Keep looking even if the eggs vanish before a live tadpole is visible.
        del world.blocks[(3, 64, 0)]
        self.now += 45
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertFalse(self.ready(state))
        world.entities.append(_mob(5, "tadpole"))
        self.now += 45
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertTrue(self.ready(state))
        drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(state.count("tadpole_bucket"), 1)

    def test_completed_egg_checks_do_not_extend_the_hatching_window(self):
        world = FrogWorld(slime=0)
        world.blocks[(3, 64, 0)] = "frogspawn"
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "蛙卵"):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.now += 690
        t3_biomes.survey_pending_frogspawn(ex, state)
        calls = len(world.calls)
        self.now += 45
        t3_biomes.survey_pending_frogspawn(ex, state)
        self.assertEqual(len(world.calls), calls)

    def test_stale_frogspawn_is_reobserved_without_walking_or_feeding(self):
        world = FrogWorld(slime=0)
        cell = (3, 64, 0)
        world.blocks[cell] = "frogspawn"
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.now += 60
        self.assertFalse(self.ready(state))
        del world.blocks[cell]
        with self.assertRaises(EnvBlocked):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertFalse(self.ready(state))
        self.assertEqual(ex.acts, [])

    def test_consumption_must_be_confirmed_before_feeding_second_parent(self):
        world = FrogWorld(frogs=[_mob(1, "frog"), _mob(2, "frog", (2.5, 64, 1.5))])
        world.reject.add(1)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "消耗"):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("slime_ball"), 2)
        self.assertFalse(self.ready(state))

    def test_duplicate_or_dead_frogs_do_not_trigger_feed_or_swamp_walk(self):
        world = FrogWorld(frogs=[_mob(1, "frog"), _mob(1, "frog"), _mob(2, "frog", alive=False)])
        world.st["biome"] = "swamp"
        ex, state = world.session()
        memo_for(state).record_biome("swamp", pos=(20, 64, 0))
        self.assertTrue(self.ready(state))
        with self.assertRaises(EnvBlocked):
            drive(t3_biomes.CatchTadpole(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(self.ready(state))
