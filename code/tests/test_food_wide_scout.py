"""Food before long work, with bounded, safety-checked alternatives."""
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.client import Client
from mcagent.loop import LoopConfig, MainLoop
from mcagent.loop.night_prep import choose_day_food
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN, rec
from mcagent.skills.food_forage import food_source_cooling
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.reach_check import move_or_fallback
from mcagent.skills.survival_food import (
    _FOOD_LANDMARK_KEY, _FOOD_WINDOW_KEY, FoodSourceBlocked, GatherFood, effective_food_restore,
    remembered_food_herd,
)
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from test_combat import CombatWorld, mob
from test_food_fallback_sources import ProvisionWorld
from test_low_hp_eating import _FoodWorld as EatingWorld
from test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain
from test_sprint1_survival_food import FoodWorld, _animal, _hostile
from test_survival import PLANT


class WideFoodTests(unittest.TestCase):
    def test_wide_search_ignores_out_of_range_food_lease_until_return(self):
        _, state = FoodWorld(food=17, health=8.63).session()
        oven = (2, 64, 0)
        lease_book_for(state).register_lease(
            oven, input_item="beef", count=1, ready_at=0, consumer="gather_food",
        )
        skill = GatherFood.for_wide_search()
        home = state.snapshot()
        for pos in ([82.5, 64.0, 0.5], [2.5, 45.0, 0.5]):
            with self.subTest(pos=pos):
                state.set_status({**home, "pos": pos})
                self.assertEqual(effective_food_restore(state), 0)
                self.assertTrue(skill.can_start(state))

        state.set_status(home)
        self.assertEqual(effective_food_restore(state), 8)

    def test_local_fishing_beats_travel_to_remembered_flock(self):
        world = ProvisionWorld(
            food=16, health=14, items={"stone_sword": 1, "fishing_rod": 1},
            blocks={(2, 63, 0): "water", **{(x, 63, 0): "stone" for x in range(13, 94)}},
            entities=[_animal("sheep", 1, (90.5, 64, 0.5))],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("sheep_flock", (90, 64, 0))
        gather = CampaignPlanner().select(state, []).skill
        drive(gather, ex, state)
        self.assertEqual(state.count("cod"), 1)
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("attack", ex.acts)

    def test_stale_flocks_do_not_hide_live_sheep_in_second_ring(self):
        world = ProvisionWorld(
            food=16, items={"stone_sword": 1},
            blocks={(x, 63, 0): "stone" for x in range(-14, 94)},
            entities=[_animal("sheep", 1, (90.5, 64, 0.5))],
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep", (-4, 64, 0))
        memo.record_landmark("sheep", (-8, 64, 0))

        drive(GatherFood.for_wide_search(), ex, state)

        self.assertGreater(state.count("mutton"), 0)
        self.assertTrue(any(op == "move_to" and args["pos"][0] < 0 for op, args in world.calls))
        self.assertEqual([args["radius"] for op, args in world.calls
                          if op == "get_entities" and args["radius"] > 48], [64, 96])

    def test_wide_food_handoff_respects_hunt_height_for_memo_and_live_rings(self):
        def walk(ex, state, target, **_):
            yield rec("move_to", ex.move_to(pos=target, rng=0.4), pos=target)
            return {"ok": True}

        for health, supplies, rise, allowed in (
            (20, {}, 24, True), (20, {}, 25, False),
            (5.2, {}, 32, True), (5.2, {}, 33, False),
            (5.2, {"bread": 1}, 25, False),
        ):
            for rings in (False, True):
                with self.subTest(health=health, supplies=supplies, rise=rise, rings=rings):
                    anchor = (50, 72 + rise, 0)
                    target = (50.5, anchor[1], 0.5)
                    origin = (0.5, 72, 0.5)
                    world = FoodWorld(
                        pos=origin, health=health, food=16, items=supplies,
                        blocks={(0, 71, 0): "stone", (50, anchor[1] - 1, 0): "stone"},
                        entities=[_animal("sheep", 1, target)],
                    )
                    ex, state = world.session()
                    if not rings:
                        memo_for(state).record_landmark("sheep_flock", anchor)
                        self.assertEqual(remembered_food_herd(state, state.st), allowed)
                    skill = GatherFood.for_wide_search()
                    with patch("mcagent.skills.survival_food.move_or_fallback", side_effect=walk):
                        drive(skill._follow_food_landmark(
                            ex, state, state.st, monotonic() + 60, epoch=ex._preempt_epoch, rings=rings,
                        ), ex)
                    self.assertEqual(tuple(state.pos), target if allowed else origin)

    def test_first_search_expands_for_food_even_below_six_hp(self):
        bush = (100, 64, 0)
        world = FoodWorld(
            food=17, health=4.7, items={"stone_sword": 1, "iron_pickaxe": 1},
            blocks={bush: "sweet_berry_bush", **{(x, 63, 0): "stone" for x in range(13, 103)}},
            block_props={bush: {"age": 3}},
        )
        ex, state = world.session()
        sent = []
        observe = world.get_entities

        def call(endpoint, body, **kwargs):
            self.assertEqual(endpoint, "get_entities")
            sent.append(body)
            return observe(**body)

        with patch.object(world, "get_entities", lambda **kw: Client.get_entities(world, **kw)), \
                patch.object(world, "call", side_effect=call, create=True):
            gather = GatherFood.for_wide_search(allow_low_hp=True)
            self.assertTrue(gather.can_start(state))
            drive(gather, ex, state)

        self.assertEqual([body["radius"] for body in sent if body["radius"] > 48], [64, 96])
        self.assertGreater(state.count("sweet_berries"), 0)

    def test_unreachable_memory_switches_to_ring_and_stays_cooled(self):
        anchor = (-32, 64, 0)
        world = FoodWorld(
            food=16, items={"stone_sword": 1},
            blocks={(x, 63, 0): "stone" for x in range(13, 68)},
            entities=[_animal("sheep", 1, (60.5, 64, 0.5))],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("sheep_flock", anchor)
        attempts = []

        def try_route(ex, state, target, **kwargs):
            if target[0] < 0:
                attempts.append(target)
                return {"ok": False}
            return (yield from move_or_fallback(ex, state, target, **kwargs))

        cache = voxel_cache_for(state)
        with (patch.object(cache, "_clock", return_value=1000) as clock,
              patch("mcagent.skills.survival_food.move_or_fallback", side_effect=try_route)):
            drive(GatherFood.for_wide_search(), ex, state)
            clock.return_value += 179
            self.assertTrue(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor, dimension="overworld"))
            clock.return_value += 1
            self.assertFalse(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor, dimension="overworld"))

        self.assertEqual(attempts, [(-31.5, 64, 0.5)])
        self.assertGreater(state.count("mutton"), 0)
        self.assertTrue(any(op == "get_entities" and args["radius"] == 64 for op, args in world.calls))

    def test_live_ring_target_gets_second_leg_before_rescan(self):
        world = FoodWorld(
            food=16, items={"stone_sword": 1},
            blocks={(x, 63, 0): "stone" for x in range(13, 94)},
            entities=[_animal("sheep", 1, (90.5, 64, 0.5))],
        )
        ex, state = world.session()
        starts = []

        def partial_first_leg(ex, state, target, **kwargs):
            if kwargs["purpose"] == "food_landmark":
                starts.append(state.pos[0])
                if len(starts) == 1:
                    # Simulate a useful but incomplete route before the per-leg timeout.
                    yield from move_or_fallback(ex, state, (32.5, 64, 0.5), **kwargs)
                    return {"ok": False}
            return (yield from move_or_fallback(ex, state, target, **kwargs))

        with patch("mcagent.skills.survival_food.move_or_fallback", side_effect=partial_first_leg):
            drive(GatherFood.for_wide_search(), ex, state)

        self.assertEqual(len(starts), 2)
        self.assertGreater(starts[1], starts[0])
        self.assertLess(starts[1], 90.5 - 48)
        self.assertGreater(state.count("mutton"), 0)

    def test_successful_local_fishing_skips_wide_scans(self):
        world = ProvisionWorld(food=16, health=14, items={"fishing_rod": 1}, blocks={(2, 63, 0): "water"})
        ex, state = world.session()
        drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(state.count("cod"), 1)
        rings = [args["radius"] for op, args in world.calls if op == "get_entities" and args["radius"] > 48]
        self.assertEqual(rings, [])
        self.assertFalse(food_source_cooling(state, "wheat", inputs=False))

    def test_fruit_in_outer_ring_without_memo(self):
        bush = (112, 64, 0)
        world = FoodWorld(
            food=16, health=14, blocks={bush: "sweet_berry_bush", **{(x, 63, 0): "stone" for x in range(13, 115)}},
            block_props={bush: {"age": 3}},
        )
        ex, state = world.session()
        drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(state.count("sweet_berries"), 3)

    def test_no_wild_food_plants_wheat_instead_of_idling(self):
        world = ProvisionWorld(food=16, health=14, completed=(PLANT,), items={"wheat_seeds": 1},
                               blocks={(1, 63, 0): "farmland"})
        ex, state = world.session()
        with self.assertRaises(FoodSourceBlocked):
            drive(CampaignPlanner().select(state, []).skill, ex, state)
        self.assertEqual(world.blocks[(1, 64, 0)], "wheat")
        self.assertTrue(food_source_cooling(state, "wheat", inputs=False))

    def test_zombie_drop_can_be_collected_and_eaten_in_daylight(self):
        zombie = mob("zombie", pos=(7.5, 64, 0.5))
        world = CombatWorld(
            {"stone_sword": 1, "shield": 1}, entities=[zombie], held="stone_sword", offhand="shield",
        )
        world.st.update(is_day=True, time_of_day=1000, food=16, health=14,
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

    def test_daytime_food_sixteen_interrupts_mining_and_long_travel_while_hurt(self):
        world = FoodWorld(food=16, health=14, items={"iron_pickaxe": 1, "stone_sword": 1})
        _, state = world.session()
        planner = CampaignPlanner()
        for name in ("mine_diamond", "survey_island"):
            with self.subTest(name=name), patch.object(
                planner, "_select_skill", return_value=PlanDecision(make(name, {}), "llm", "old choice")
            ):
                self.assertEqual(planner.select(state, []).skill.name, "gather_food")

    def test_unavailable_cooked_food_lease_does_not_block_wide_scans(self):
        bush = (112, 64, 0)
        for furnace, window_blocked in (((80, 64, 0), False), ((2, 64, 1), True)):
            with self.subTest(furnace=furnace, window_blocked=window_blocked):
                world = FoodWorld(
                    food=17, health=9, items={"wheat": 2},
                    blocks={bush: "sweet_berry_bush", furnace: "furnace",
                            **{(x, 63, 0): "stone" for x in range(13, 115)}},
                    block_props={bush: {"age": 3}},
                )
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(furnace, input_item="mutton", count=2, ready_at=0, consumer="gather_food")
                if window_blocked:
                    voxel_cache_for(state).mark_unreachable(_FOOD_WINDOW_KEY, furnace, dimension="overworld", ttl_s=60)

                self.assertEqual(effective_food_restore(state), 0)
                self.assertTrue(GatherFood.for_wide_search().can_start(state))
                choice = choose_day_food(CampaignPlanner().rules, state, state.snapshot())
                self.assertIsNotNone(choice)
                self.assertEqual(choice.skill.goal, "survival:gather_food_wide")
                drive(choice.skill, ex, state)

                self.assertEqual(state.count("sweet_berries"), 3)
                self.assertEqual([args["radius"] for op, args in world.calls
                                  if op == "get_entities" and args["radius"] > 48], [64, 96])
                self.assertTrue(any(op == "find_blocks" and args["radius"] == 128
                                    for op, args in world.calls))
                self.assertNotIn("window_view", ex.acts)
                self.assertIs(book.get_lease(furnace), lease)

    def test_ready_nearby_lease_is_collected_before_wide_scans(self):
        furnace = (2, 64, 0)
        world = FoodWorld(food=16, health=9, blocks={furnace: "furnace"})
        world.furnace["output"] = [{"name": "cooked_mutton", "count": 2}]
        ex, state = world.session()
        lease_book_for(state).register_lease(furnace, input_item="mutton", count=2, ready_at=0, consumer="gather_food")

        choice = choose_day_food(CampaignPlanner().rules, state, state.snapshot())
        self.assertIsNotNone(choice)
        drive(choice.skill, ex, state)

        self.assertEqual(state.count("cooked_mutton"), 2)
        self.assertFalse(any(op == "get_entities" and args["radius"] > 48 for op, args in world.calls))

    def test_safety_preemption_does_not_delay_hunting_but_failed_route_does(self):
        world = FoodWorld(food=16, health=12, items={"stone_sword": 1},
                          entities=[_animal("sheep", 1, (8.5, 64, 0.5))])
        ex, state = world.session()
        planner = CampaignPlanner()
        loop = MainLoop(world, state, ex, planner, config=LoopConfig(enable_monitor=False))
        mine = PlanDecision(make("mine_diamond", {}), "llm", "old choice")
        with patch.dict(_COOLDOWN, clear=True), patch.object(planner, "_select_skill", return_value=mine):
            gather = planner.select(state, []).skill
            self.assertIsInstance(gather, GatherFood)
            for code, brake in (("interrupted", "safety_preempted"), ("void_risk", None)):
                with self.subTest(code=code):
                    loop._finish_skill_attempt(gather, "replan", code, 5, brake_outcome=brake)
                    world.st["health"] = 4.7  # Safe again, but the normal wide-search health floor would reject it.
                    state.set_status(world.status())
                    retry = planner.select(state, []).skill
                    self.assertIsInstance(retry, GatherFood)
                    self.assertIsNot(gather, retry)
            drive(retry, ex, state)
            self.assertGreater(state.count("mutton"), 0)
            retry = GatherFood.for_wide_search()
            loop._finish_skill_attempt(retry, "replan", "path_not_found", 5)
            self.assertTrue(retry.is_cooling(state))

    def test_empty_search_cools_before_another_dispatch(self):
        world = ProvisionWorld(food=16, health=14, items={"stone_sword": 1, "fishing_rod": 1})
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

                planner = CampaignPlanner()
                with (patch("mcagent.skills.night_shelter.time.monotonic", lambda: now),
                      patch("mcagent.skills.night_shelter.time.sleep", sleep)):
                    drive(planner.select(state, []).skill, ex, state)
                    if not hostile:
                        next_choice = planner.select(state, [])
                        self.assertIsNone(next_choice.skill)
                        world.set_dawn(18000, ("zombie", 20))
                        state.set_status(world.status())
                        self.assertIsInstance(planner.select(state, []).skill, NightShelter)
                        world.set_dawn(1000)
                        state.set_status(world.status())
                        next_choice = planner.select(state, [])
                        self.assertIsInstance(next_choice.skill, GatherFood)
                        self.assertEqual(next_choice.skill.args["target_restore"], 8)
                self.assertEqual(now - started, 120)
                if hostile:
                    self.assertEqual(state.pos, pit)
                    self.assertTrue(state.is_in_sealed_shelter())
                else:
                    self.assertGreater(state.pos[1], pit[1])
                    self.assertFalse(state.is_in_sealed_shelter())
