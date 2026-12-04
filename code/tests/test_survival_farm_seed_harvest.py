import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base as skill_base
from mcagent.skills.food_forage import food_source_cooling
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_farm import BreedAnimal, PlantSeed, _gather_wheat
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_food_fallback_sources import ShoreKelpWorld
from test_sprint1_survival_food import FoodWorld, _animal


_PATCHES = ((6, 64, 0), (7, 64, 0), (-7, 64, 0), (0, 64, 10), (0, 64, -12))
_STANDS = [[5.5, 64, 0.5], [-5.5, 64, 0.5], [0.5, 64, 9.5]]


class Meadow(ScriptedWorld):
    def __init__(self, grass, *, floor=None):
        if floor is None:
            floor = ((x, 63, z) for x in range(-16, 29) for z in range(-16, 17))
        super().__init__(blocks={**dict.fromkeys(floor, "stone"), **grass}, items={"stone_hoe": 1})
        self.st.update(dimension="overworld", server="world-a")
        self.sources = grass.copy()
        self.drops = []

    def find_blocks(self, types=None, radius=16, limit=20, **_):
        return {"blocks": [{"pos": pos, "name": name} for pos, name in self.sources.items()
                           if name in types and self.blocks.get(pos) == name][:limit]}

    def get_entities(self, **_):
        return {"entities": self.drops}

    def move_targets(self):
        return [req["pos"] for op, req in self.calls if op == "move_to"]


def arrive(world, *, pos, **_):
    world.st["pos"] = list(pos)
    return {"pos": list(pos)}


def cut(world, *, pos, collect, **_):
    if collect:
        raise AssertionError("grass must be cut without starting automatic pickup")
    return {"dug": world.blocks.pop(tuple(pos))}


def cut_and_pick_up(world, **request):
    receipt = cut(world, **request)
    world.items["wheat_seeds"] = 1
    return receipt


def no_path():
    return ApiError("path_not_found", "no path")


class BreedAnimalMenuTests(unittest.TestCase):
    def test_breed_menu_offers_only_startable_species(self):
        for items, expected in (
            ({"wheat_seeds": 2}, ("auto", "chicken")),
            ({"wheat": 2}, ("auto", "cow", "sheep")),
            ({"hay_block": 1}, ("auto", "cow", "sheep")),
        ):
            with self.subTest(items=items):
                world = ScriptedWorld(blocks={(0, 63, 0): "grass_block"}, items=items)
                world.st.update(dimension="overworld", is_day=True, time_of_day=6000)
                _, state = world.session()

                reason, params = BreedAnimal.menu_entry(state)

                self.assertEqual(reason, "")
                choices = params["animal"].choices
                self.assertEqual(choices, expected)
                for animal in choices:
                    self.assertTrue(BreedAnimal(animal=animal).can_start(state), animal)


class BreedFlockRescanTests(unittest.TestCase):
    def test_rescans_from_twelve_blocks_and_only_prunes_an_empty_flock(self):
        first, second = (16, 64, 0), (26, 64, 0)
        for sheep_present in (False, True):
            with self.subTest(sheep_present=sheep_present):
                world = ScriptedWorld(
                    blocks=dict.fromkeys(((x, 63, 0) for x in (0, 4, 26)), "stone"),
                    items={"wheat": 2},
                )
                world.st.update(dimension="overworld", is_day=True, time_of_day=6000)
                sheep = _animal("sheep", 21, (17.5, 64, 0.5))
                scans = []

                def observe_animals(world, *, types, radius):
                    x = world.st["pos"][0]
                    scans.append(x)
                    seen = sheep_present and "sheep" in types and abs(x - sheep["pos"][0]) <= radius
                    return {"entities": [sheep] if seen else []}

                world.queue("advancements", {"ready": True, "advancements": []})
                world.queue("get_entities", *([observe_animals] * 5))
                world.queue("move_to", lambda w, **_: arrive(w, pos=(4.5, 64, 0.5)), arrive)
                ex, state = world.session()
                memo = memo_for(state)
                for anchor in (first, second):
                    memo.record_landmark("sheep_flock", anchor)

                with self.assertRaises(EnvBlocked) as stopped:
                    drive(BreedAnimal(animal="sheep"), ex, state)
                self.assertEqual(stopped.exception.missing_predicate, "reachable_pair:sheep")

                self.assertEqual(scans, [0.5, 4.5, 4.5, 26.5, 26.5])
                self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "move_to"],
                                 [(16.5, 64, 0.5), (26.5, 64, 0.5)])
                self.assertEqual(memo.landmarks("sheep_flock"), [first] if sheep_present else [])
                self.assertTrue(memo.is_blocked(first, category="landmark", error_code="empty_flock_anchor"))
                self.assertTrue(memo.is_blocked(second, category="landmark", error_code="empty_flock_anchor"))


class SeedHarvestTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("mcagent.skills.survival_farm.monotonic", return_value=100))

    def test_cutting_resumes_after_landing_on_the_new_footing(self):
        world = Meadow({(1, 64, 0): "fern", (2, 64, 0): "short_grass"}, floor={(0, 63, 0), (1, 63, 0)})

        def step_off(world, **request):
            world.st.update(pos=[0.95, 64.2, 0.5], on_ground=False)
            return cut(world, **request)

        def land(_delay):
            world.st.update(pos=[1.5, 64, 0.5], on_ground=True)

        world.queue("dig", step_off, cut_and_pick_up)
        ex, state = world.session()
        with patch("mcagent.skills.field.time.sleep", side_effect=land):
            drive(_gather_wheat(ex, state, 1), ex)

        self.assertEqual(state.pos, [1.5, 64, 0.5])
        self.assertEqual(state.count("wheat_seeds"), 1)
        world.assert_exhausted()

    def test_passable_cover_above_solid_ground_does_not_block_cutting(self):
        for cover in ("short_grass", "leaf_litter"):
            with self.subTest(cover=cover):
                world = Meadow({(1, 64, 0): "fern"})
                world.blocks[(0, 64, 0)] = cover
                world.st["pos"][1] = 64.1  # Rounded status for feet within the cover cell.
                world.queue("dig", cut_and_pick_up)
                ex, state = world.session()

                drive(_gather_wheat(ex, state, 1), ex)

                self.assertEqual(state.count("wheat_seeds"), 1)
                self.assertEqual(world.blocks[(0, 64, 0)], cover)

    def test_cover_without_solid_ground_does_not_supply_support(self):
        world = Meadow({(0, 64, 0): "leaf_litter", (1, 64, 0): "fern"}, floor=())
        world.st["pos"][1] = 64.1
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as raised:
            drive(_gather_wheat(ex, state, 1), ex)

        self.assertEqual(raised.exception.missing_predicate, "seed_stance")
        self.assertEqual((raised.exception.wake_on, raised.exception.retry_after_s), ("cooldown", 20))
        self.assertEqual(ex.acts, [])

    def test_wheat_replan_cools_the_source_but_allows_kelp(self):
        world = ShoreKelpWorld(
            blocks={(1, 63, 0): "kelp", (-2, 64, 0): "furnace"},
            items={"coal": 1, "wheat_seeds": 1},
        )
        ex, state = world.session()
        with (patch("mcagent.skills.survival_food.farm_food_wheat",
                    side_effect=Replan("到点后未确认脚下支撑和交互距离")),
              patch("mcagent.skills.survival_food.time.sleep"),
              patch("mcagent.skills.food_forage.sleep", side_effect=world.settle_pickup)):
            drive(GatherFood(), ex, state)

        self.assertTrue(food_source_cooling(state, "wheat", inputs=True))
        self.assertEqual(state.count("dried_kelp"), 1)

    def test_wheat_interruptions_do_not_cool_the_source_or_start_kelp(self):
        for reason, cause in (
            ("动作被安全层抢占", None),
            ("safety_preempted", None),
            ("session_interrupted", None),
            ("动作失败", ApiError("not_connected", "连接已断开")),
            ("动作失败", ApiError("interrupted", "受击", {"cause": "hurt"})),
        ):
            with self.subTest(reason=reason, cause=cause):
                kelp = (2, 63, 0)
                world = FoodWorld(
                    blocks={(1, 63, 0): "water", kelp: "kelp", (-2, 64, 0): "furnace"},
                    items={"coal": 1, "wheat_seeds": 1},
                )
                ex, state = world.session()
                interrupt = Replan(reason)
                interrupt.__cause__ = cause
                with (patch("mcagent.skills.survival_food.farm_food_wheat", side_effect=interrupt),
                      self.assertRaises(Replan) as raised):
                    drive(GatherFood(), ex, state)

                self.assertIs(raised.exception, interrupt)
                self.assertFalse(food_source_cooling(state, "wheat", inputs=True))
                self.assertEqual(world.blocks[kelp], "kelp")

    def test_wheat_replan_with_no_alternative_food_hangs_up_as_source_missing(self):
        world = FoodWorld()
        ex, state = world.session()
        with (patch("mcagent.skills.survival_food.farm_food_wheat", side_effect=Replan("耕地已变化")),
              self.assertRaises(EnvBlocked) as raised):
            drive(GatherFood(cook=False), ex, state)

        self.assertTrue(food_source_cooling(state, "wheat", inputs=False))
        self.assertEqual(raised.exception.missing_predicate, "food_source")

    def test_plant_suspends_on_leaves_until_cell_or_inventory_changes(self):
        self.enterContext(patch.dict(skill_base._COOLDOWN, clear=True))
        for carried_seed in (False, True):
            with self.subTest(carried_seed=carried_seed):
                world = Meadow({})
                world.blocks[(0, 63, 0)] = "oak_leaves"
                if carried_seed:
                    world.items["wheat_seeds"] = 1
                world.queue("advancements", {"ready": True, "advancements": []})
                ex, state = world.session()
                planner = CampaignPlanner(mode="focus", focus_skill=PlantSeed.name,
                                          registry={PlantSeed.name: PlantSeed})
                skill = planner.select(state, []).skill
                self.assertIsInstance(skill, PlantSeed)
                with self.assertRaises(EnvBlocked) as raised:
                    drive(skill, ex, state)
                self.assertEqual(raised.exception.missing_predicate, "solid_surface_stance")
                self.assertEqual(raised.exception.wake_on, "cell_or_inventory_changed")
                planner.record_environment_block(skill, raised.exception, state)

                for x in (0.6, 0.4, 0.5):
                    world.st["pos"][0] = x
                    state.set_status(world.status())
                    self.assertIsNone(planner.select(state, []).skill)
                self.assertEqual(ex.acts, [])
                if carried_seed:
                    world.st["pos"][0] = 1.5  # 干地，仍在同一区块。
                    state.set_status(world.status())
                else:
                    world.items["wheat_seeds"] = 1
                    state.set_inventory(world.inventory())
                self.assertIsInstance(planner.select(state, []).skill, PlantSeed)
                world.assert_exhausted()

    def stall_meadow(self):
        world = Meadow(dict.fromkeys(_PATCHES, "short_grass"))
        world.queue("advancements", {"ready": True, "advancements": []})
        world.queue("move_to", ApiError("stalled", "stalled_early"), no_path(), no_path())
        ex, state = world.session()
        skill = PlantSeed()
        with self.assertRaisesRegex(EnvBlocked, "连续 3 次") as raised:
            drive(skill, ex, state)
        self.assertEqual(raised.exception.missing_predicate, "reachable_wheat_seeds")
        # The x=6 and x=7 plants have distinct stands, but share a grass cluster.
        self.assertEqual(world.move_targets(), _STANDS)
        planner = RulePlanner()
        planner.record_environment_block(skill, raised.exception, state)
        return world, ex, state, planner

    def test_cached_seed_approach_switches_grass_clusters(self):
        world = Meadow({(6, 64, 0): "short_grass", (0, 64, 10): "fern"})
        world.queue("move_to", ApiError("stalled", "stalled_early"), arrive)
        world.queue("dig", cut_and_pick_up)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "stalled_early"):
            ex.move_to(pos=[5.5, 64, 0.5], retries=0)

        steps = drive(_gather_wheat(ex, state, 1), ex)

        self.assertEqual(steps[0]["error_code"], "unreachable_recent")
        self.assertEqual(world.move_targets(), [[5.5, 64, 0.5], [0.5, 64, 9.5]])
        self.assertEqual(state.count("wheat_seeds"), 1)
        world.assert_exhausted()

    def test_cached_final_approach_suspends_until_cooldown(self):
        world = Meadow({(6, 63, 0): "farmland"})
        world.items["wheat_seeds"] = 1
        world.queue("advancements", {"ready": True, "advancements": []})
        world.queue("move_to", ApiError("stalled", "stalled_early"))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "stalled_early"):
            ex.move_to(pos=[5.5, 64, 0.5], retries=0)
        skill = PlantSeed()

        with self.assertRaises(EnvBlocked) as raised:
            drive(skill, ex, state)

        blocked = raised.exception
        self.assertEqual(blocked.missing_predicate, "reachable_planting_site:farmland")
        self.assertEqual(blocked.wake_on, "cooldown")
        self.assertEqual(skill.last["error_code"], "unreachable_recent")
        self.assertEqual(world.move_targets(), [[5.5, 64, 0.5]])
        self.assertEqual(state.count("wheat_seeds"), 1)
        self.assertNotIn("use_item", ex.acts)
        planner = RulePlanner(clock=self.clock)
        planner.record_environment_block(skill, blocked, state)
        self.clock.return_value = 100 + blocked.retry_after_s - 0.1
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(PlantSeed.goal))
        self.clock.return_value = 100 + blocked.retry_after_s
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(PlantSeed.goal))
        world.assert_exhausted()

    def test_first_stall_reaches_planting_backoff_without_a_second_request(self):
        world = Meadow({(6, 63, 0): "farmland"})
        world.items["wheat_seeds"] = 1
        world.queue("advancements", {"ready": True, "advancements": []})
        world.queue("move_to", ApiError("stalled", "stalled_early"))
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as raised:
            drive(PlantSeed(), ex, state)

        self.assertEqual(raised.exception.wake_on, "cooldown")
        self.assertEqual(world.move_targets(), [[5.5, 64, 0.5]])
        self.assertEqual(state.count("wheat_seeds"), 1)
        world.assert_exhausted()

    def test_hurt_after_cached_final_approach_is_not_suspended_as_missing_site(self):
        world = Meadow({(6, 63, 0): "farmland"})
        world.items["wheat_seeds"] = 1
        world.queue("advancements", {"ready": True, "advancements": []})
        world.queue("move_to", ApiError("stalled", "stalled_early"))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "stalled_early"):
            ex.move_to(pos=[5.5, 64, 0.5], retries=0)
        skill = PlantSeed()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["error_code"], "unreachable_recent")
        world.st["health"] = 19

        with self.assertRaisesRegex(Replan, "受伤") as raised:
            drive(skill, ex, state)

        self.assertNotIsInstance(raised.exception, EnvBlocked)
        self.assertEqual(world.move_targets(), [[5.5, 64, 0.5]])
        self.assertNotIn("use_item", ex.acts)
        world.assert_exhausted()

    def test_chunk_oscillation_does_not_wake_routes_but_local_ferns_are_cut(self):
        world, ex, state, planner = self.stall_meadow()
        for x in (-0.5, 0.5, -0.5):
            world.st["pos"][0] = x
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertIsNotNone(planner.environment_block(PlantSeed.goal))
            with self.assertRaises(EnvBlocked):
                drive(_gather_wheat(ex, state, 1), ex)
        for pos, name in (((-2, 64, 0), "fern"), ((-3, 64, 0), "large_fern")):
            world.sources[pos] = world.blocks[pos] = name
        world.queue("dig", cut, cut_and_pick_up)
        drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(world.move_targets(), _STANDS)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "dig"], [(-2, 64, 0), (-3, 64, 0)])
        self.assertEqual(state.count("wheat_seeds"), 1)
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(PlantSeed.goal))

    def test_twelve_horizontal_blocks_wake_within_same_chunk(self):
        world, ex, state, planner = self.stall_meadow()
        for x, blocked in ((12.4, True), (12.5, False)):
            world.st["pos"][0] = x
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertEqual(planner.environment_block(PlantSeed.goal) is not None, blocked)
        world.queue("move_to", arrive)
        world.queue("dig", cut, cut_and_pick_up)
        drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(len(world.move_targets()), 4)
        self.assertNotIn(world.move_targets()[-1], _STANDS)
        self.assertEqual(state.count("wheat_seeds"), 1)

    def test_new_anchor_cannot_reuse_failed_stand_even_outside_pause_before_expiry(self):
        old, new = (6, 64, 0), (5, 64, 1)
        world = Meadow({old: "short_grass"}, floor={(0, 63, 0), (5, 63, 0), (12, 63, 0)})
        world.queue("move_to", no_path(), arrive)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(_gather_wheat(ex, state, 1), ex)
        del world.blocks[old]
        world.sources[new] = world.blocks[new] = "fern"
        world.st["pos"][0] = 12.5
        self.clock.return_value = 219.9
        with self.assertRaises(EnvBlocked) as raised:
            drive(_gather_wheat(ex, state, 1, planting=True), ex)
        planner = RulePlanner()
        planner.record_environment_block(PlantSeed(), raised.exception, state)
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(PlantSeed.goal))
        self.assertEqual(world.move_targets(), [[5.5, 64, 0.5]])
        self.clock.return_value = 220
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(PlantSeed.goal))
        world.queue("dig", cut_and_pick_up)
        drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(world.move_targets(), [[5.5, 64, 0.5]] * 2)

    def test_existing_drop_is_pickable_while_grass_routes_are_paused(self):
        world, ex, state, planner = self.stall_meadow()
        world.drops = [{"id": 123, "name": "item", "item": "wheat_seedsx1", "pos": [1.5, 64, 0.5]}]

        def pick_up(world, *, entity_id, rng, **_):
            self.assertEqual((entity_id, rng), (123, 0.5))
            world.items["wheat_seeds"] = 1
            return arrive(world, pos=[1.5, 64, 0.5])

        world.queue("move_to", pick_up)
        drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(state.count("wheat_seeds"), 1)
        self.assertEqual(world.move_targets(), _STANDS + [None])
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(PlantSeed.goal))

    def test_failed_drop_cell_is_not_retried_as_grass_stand(self):
        world = Meadow({(6, 64, 0): "short_grass"}, floor={(0, 63, 0), (5, 63, 0)})
        world.drops = [{"id": 123, "name": "item", "item": "wheat_seedsx1", "pos": [5.4, 64, 0.5]}]
        world.queue("move_to", no_path())
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(world.move_targets(), [None])

    def test_inventory_seed_wakes_without_movement(self):
        _, _, state, planner = self.stall_meadow()
        state.set_inventory({"items": [{"name": "beetroot_seeds", "count": 1, "slot": 0}]})
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(PlantSeed.goal))

    def test_world_and_dimension_do_not_inherit_failed_stands(self):
        for change in ({"server": "world-b"}, {"dimension": "the_nether"}):
            with self.subTest(change=change):
                world = Meadow({(6, 64, 0): "short_grass"})
                world.queue("move_to", no_path(), arrive)
                world.queue("dig", cut_and_pick_up)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(_gather_wheat(ex, state, 1), ex)
                world.st.update(change)
                drive(_gather_wheat(ex, state, 1), ex)
                self.assertEqual(world.move_targets(), [[5.5, 64, 0.5]] * 2)

    def test_unloaded_candidate_is_skipped_without_poisoning_later_navigation(self):
        for error in (ApiError("not_loaded", "Target block chunk not loaded"),
                      ApiError("stalled", "chunk missing", {"target_unloaded": True})):
            with self.subTest(code=error.code):
                world = Meadow({(6, 64, 0): "short_grass", (0, 64, 10): "fern"})
                world.queue("move_to", error, arrive)
                world.queue("dig", cut)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(_gather_wheat(ex, state, 1), ex)
                self.assertEqual(world.move_targets(), [[5.5, 64, 0.5], [0.5, 64, 9.5]])
                world.st["pos"] = [0.5, 64, 0.5]
                world.queue("move_to", arrive)
                world.queue("dig", cut_and_pick_up)
                drive(_gather_wheat(ex, state, 1), ex)
                self.assertEqual(world.move_targets()[-1], [5.5, 64, 0.5])

    def test_successful_approach_resets_consecutive_failures(self):
        patches = ((6, 64, 0), (-7, 64, 0), (0, 64, 8), (8, 64, 8), (-10, 64, 8))
        world = Meadow(dict.fromkeys(patches, "short_grass"))
        world.queue("move_to", no_path(), no_path(), arrive, no_path(), arrive)
        world.queue("dig", cut, cut_and_pick_up)
        ex, state = world.session()
        drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(ex.acts, ["move_to"] * 3 + ["dig", "move_to", "move_to", "dig"])
        self.assertEqual(state.count("wheat_seeds"), 1)

    def test_unsafe_move_outcome_stops_before_next_candidate(self):
        for changed in ({"health": 19}, {"dimension": "the_nether"}, {"in_water": True}, {}):
            with self.subTest(changed=changed):
                world = Meadow({(6, 64, 0): "short_grass", (-7, 64, 0): "fern"})

                def miss(world, *, stop_on, **_):
                    self.assertEqual(stop_on, ("hurt", "death"))
                    world.st.update(changed)
                    if not changed:
                        del world.blocks[(0, 63, 0)]
                    raise no_path()

                world.queue("move_to", miss)
                ex, state = world.session()
                with self.assertRaises(Replan) as raised:
                    drive(_gather_wheat(ex, state, 1), ex)
                if "health" in changed or "dimension" in changed:
                    self.assertNotIsInstance(raised.exception, EnvBlocked)
                else:
                    self.assertIsInstance(raised.exception, EnvBlocked)
                    self.assertEqual(raised.exception.missing_predicate, "seed_stance")
                self.assertEqual(ex.acts, ["move_to"])

    def test_hurt_during_batch_stops_before_next_cut(self):
        world = Meadow({(1, 64, 0): "fern", (2, 64, 0): "large_fern"})

        def hurt(world, **request):
            world.st["health"] = 19
            return cut(world, **request)

        world.queue("dig", hurt)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "受伤"):
            drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(ex.acts, ["dig"])

    def test_approach_accepts_six_blocks_of_elevation_not_seven(self):
        world = Meadow({(6, 71, 0): "short_grass", (12, 70, 0): "short_grass"})
        world.blocks.update({(5, 70, 0): "stone", (11, 69, 0): "stone"})
        world.queue("move_to", no_path())
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(_gather_wheat(ex, state, 1), ex)
        self.assertEqual(world.move_targets(), [[11.5, 70, 0.5]])

    def test_does_not_plant_from_mine_even_with_seed_and_hoe(self):
        world = ScriptedWorld(pos=(0.5, 54, 0.5), blocks={(0, 53, 0): "stone", (0, 56, 0): "deepslate"},
                              items={"wheat_seeds": 1, "stone_hoe": 1})
        world.st["dimension"] = "overworld"
        world.queue("advancements", {"ready": True, "advancements": []})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as raised:
            drive(PlantSeed(), ex, state)
        self.assertEqual(raised.exception.missing_predicate, "surface_planting_site")
        self.assertEqual(ex.acts, [])
