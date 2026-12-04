"""Food before long work, with bounded, safety-checked alternatives."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.skills import make
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.survival_food import FoodSourceBlocked
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_combat import CombatWorld, mob
from test_food_fallback_sources import ProvisionWorld
from test_low_hp_eating import _FoodWorld as EatingWorld
from test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain
from test_sprint1_survival_food import FoodWorld, _animal, _hostile
from test_survival import PLANT


class WideFoodTests(unittest.TestCase):
    def test_remembered_flock_at_ninety_blocks_beats_local_fishing(self):
        world = ProvisionWorld(
            food=16, items={"stone_sword": 1, "fishing_rod": 1},
            blocks={(2, 63, 0): "water", **{(x, 63, 0): "stone" for x in range(13, 94)}},
            entities=[_animal("sheep", 1, (90.5, 64, 0.5))],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("sheep_flock", (90, 64, 0))
        gather = CampaignPlanner().select(state, []).skill
        drive(gather, ex, state)
        self.assertGreater(state.pos[0], 48.5)
        self.assertGreater(state.count("mutton"), 0)
        self.assertNotIn("use_item", ex.acts)

    def test_empty_rings_fall_through_to_fishing(self):
        world = ProvisionWorld(food=16, items={"fishing_rod": 1}, blocks={(2, 63, 0): "water"})
        ex, state = world.session()
        drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(state.count("cod"), 1)
        rings = [args["radius"] for op, args in world.calls if op == "get_entities" and args["radius"] > 48]
        self.assertEqual(rings, [64, 96, 128])

    def test_fruit_in_outer_ring_without_memo(self):
        bush = (112, 64, 0)
        world = FoodWorld(
            food=16, blocks={bush: "sweet_berry_bush", **{(x, 63, 0): "stone" for x in range(13, 115)}},
            block_props={bush: {"age": 3}},
        )
        ex, state = world.session()
        drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(state.count("sweet_berries"), 3)

    def test_no_wild_food_plants_wheat_instead_of_idling(self):
        world = ProvisionWorld(food=16, completed=(PLANT,), items={"wheat_seeds": 1},
                               blocks={(1, 63, 0): "farmland"})
        ex, state = world.session()
        with self.assertRaises(FoodSourceBlocked):
            drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(world.blocks[(1, 64, 0)], "wheat")

    def test_zombie_drop_can_be_collected_and_eaten_in_daylight(self):
        zombie = mob("zombie", pos=(7.5, 64, 0.5))
        world = CombatWorld(
            {"stone_sword": 1, "shield": 1}, entities=[zombie], held="stone_sword", offhand="shield",
        )
        world.st.update(is_day=True, time_of_day=1000, food=16,
                        nearest_hostile={"id": zombie["id"], "name": "zombie", "dist": 7})
        world.attack_result(loot={"rotten_flesh": 1})
        ex, state = world.session()
        planner = CampaignPlanner()
        old = PlanDecision(make("mine_diamond", {}), "llm", "old choice")
        with patch.object(planner, "_select_skill", return_value=old):
            drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(state.count("rotten_flesh"), 1)

        eater = EatingWorld({"rotten_flesh": state.count("rotten_flesh")}, hp=18, food=16)
        eater.st.update(is_day=True, time_of_day=1000)
        ex, state = eater.session()
        drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(eater.st["food"], 20)

    def test_daytime_food_sixteen_interrupts_mining_and_long_travel(self):
        world = FoodWorld(food=16, health=18, items={"iron_pickaxe": 1, "stone_sword": 1})
        _, state = world.session()
        planner = CampaignPlanner()
        for name in ("mine_diamond", "survey_island"):
            with self.subTest(name=name), patch.object(
                planner, "_select_skill", return_value=PlanDecision(make(name, {}), "llm", "old choice")
            ):
                self.assertEqual(planner.select(state, []).skill.name, "gather_food")

    def test_empty_search_cools_before_another_dispatch(self):
        world = ProvisionWorld(food=16, items={"stone_sword": 1, "fishing_rod": 1})
        ex, state = world.session()
        planner = CampaignPlanner()
        gather = planner.select(state, []).skill
        with self.assertRaises(FoodSourceBlocked) as failed:
            drive(gather, ex, state)
        planner.record_environment_block(gather, failed.exception, state)
        next_choice = planner.select(state, [])
        self.assertEqual(next_choice.skill.name, "scout_island")

    def test_low_hp_in_pit_eats_rotten_flesh_without_waiting(self):
        world = EatingWorld({"rotten_flesh": 1}, hp=3, food=16)
        world.st.update(is_day=False, time_of_day=15000)
        ex, state = world.session()
        state.set_sealed_shelter({"pos": state.pos, "dim": "overworld", "kind": "dig3_fill1"})
        with patch("mcagent.skills.night_shelter.time.sleep") as sleep:
            wait = NightShelter(max_wait_s=2)._wait_inside(ex, state)
            self.assertEqual(next(wait)["op"], "use_item")
            wait.close()
        self.assertEqual(world.st["food"], 20)
        sleep.assert_not_called()

    def test_hungry_night_pit_rechecks_at_120_and_only_exits_if_clear(self):
        for hostile in (False, True):
            with self.subTest(hostile=hostile):
                world = _ShelterGridWorld(blocks=_flat_terrain(radius=12), items={"dirt": 4}, tod_seq=[18000])
                ex, state = world.session()
                drive(NightShelter(max_wait_s=0), ex, state)
                self.assertTrue(state.is_in_sealed_shelter())
                pit = state.pos
                world.st.update(health=3, food=16)
                if hostile:  # The fresh entity scan, not the status summary, discovers this zombie.
                    world.hostiles.append(_hostile("zombie", 1, (2.5, 64, 0.5), dist=3))
                state.set_status(world.status())
                started = now = 1000.0

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                with (patch("mcagent.skills.night_shelter.time.monotonic", lambda: now),
                      patch("mcagent.skills.night_shelter.time.sleep", sleep)):
                    drive(CampaignPlanner().select(state, []).skill, ex, state)
                self.assertEqual(now - started, 120)
                if hostile:
                    self.assertEqual(state.pos, pit)
                    self.assertTrue(state.is_in_sealed_shelter())
                else:
                    self.assertGreater(state.pos[1], pit[1])
                    self.assertFalse(state.is_in_sealed_shelter())
