"""Local food supply, emergency eating and departure policy regressions."""
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.loop.starter_skills import best_food
from mcagent.runtime import Replan, Safety
from mcagent.skills import REGISTRY, make
from mcagent.skills.food_forage import harvest_oak_apples, harvest_shore_kelp
from mcagent.skills.survival_food import FoodSourceBlocked, GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from test_low_hp_eating import _FoodWorld as EatingWorld
from test_sprint1_survival_food import FoodWorld, _animal
from test_survival import FISH, PLANT, progress


def block_local_food(planner, state, *, wide=False):
    skill = GatherFood.for_wide_search() if wide else make("gather_food", {})
    planner.record_environment_block(
        skill, FoodSourceBlocked(
            "无宽域食源" if wide else "无近场食源", seen_prey=set(), empty_scan=False, wide=wide,
        ), state,
    )


class ProvisionWorld(FoodWorld):
    def __init__(self, *, completed=(), **kwargs):
        super().__init__(**kwargs)
        self.completed = list(completed)

    def advancements(self, status="completed", include_recipes=False):
        return {"ready": True, "advancements": [progress(adv)["advancements"][0] for adv in self.completed]}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if pos is not None and item == "wheat_seeds":
            self._need(item)
            x, y, z = pos
            self.items[item] -= 1
            self.blocks[x, y + 1, z] = "wheat"
            self.block_props[x, y + 1, z] = {"age": 0}
            return {"used": {item: 1}}
        return super().interact(pos, entity_id, item, stop_on=stop_on)

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "oak_leaves" and tool == "hand":
            if collect:
                self.items["oak_leaves"] -= 1
            x, y, z = pos
            self.entities.append({
                "id": self._next_drop_id, "type": "item", "name": "item",
                "item": "applex1", "pos": [x + 0.5, y - 1, z + 0.5],
            })
            self._next_drop_id += 1
        if result["dug"] == "wheat" and collect:
            self.items["wheat_seeds"] = self.items.get("wheat_seeds", 0) + 1
        return result

    def craft(self, item, count=1, *, stop_on=None):
        if item == "fishing_rod":
            self.items["string"] -= 2 * count
            self.items["stick"] -= 3 * count
            self.items[item] = self.items.get(item, 0) + count
            return {"crafted": item, "gained": count}
        return super().craft(item, count, stop_on=stop_on)

    def use_item(self, item, **kwargs):
        self._need(item)
        self.calls.append(("use_item", {"item": item, **kwargs}))
        self.items["cod"] = self.items.get("cod", 0) + 1
        return {"caught": {"name": "cod"}}


class ShoreKelpWorld(FoodWorld):
    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "kelp":
            x, y, z = pos
            self.blocks[tuple(pos)] = "water"
            if collect:
                # Gateway auto-pickup takes the player off the bank.
                self.st.update(pos=[x + 0.45, y, z + 0.5], on_ground=False, in_water=True)
            else:
                self.entities.append({"id": self._next_drop_id, "type": "item", "name": "item",
                                      "item": "kelpx1", "pos": [x + 0.45, y + 0.9, z + 0.5]})
                self._next_drop_id += 1
        return result

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        self.st.update(in_water=False, on_ground=True)
        return result

    def settle_pickup(self, _seconds):
        self._pickup_nearby_drops(pickup_radius=1)


class FoodFallbackTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_empty_landmark_rescan_prunes_sheep_around_scan_origin(self):
        world = FoodWorld(blocks={(x, 63, 0): "stone" for x in range(13, 101)}, food=16)
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (70, 64, 0)
        outside = (89, 64, 0)
        for cell in (anchor, (76, 64, 19), (76, 64, -19), outside):
            memo.record_landmark("sheep", cell)
        memo.record_landmark("village", (85, 64, 0))

        with patch("mcagent.skills.food_forage.monotonic", return_value=100.0) as clock:
            with self.assertRaisesRegex(FoodSourceBlocked, r"\(70, 64, 0\) 方向复扫仍未获食"):
                drive(make("gather_food", {"cook": False}), ex, state)
            self.assertEqual(memo.landmarks("sheep"), [outside])
            self.assertEqual(memo.landmarks("village"), [(85, 64, 0)])
            # The retained village is nearer than the sheep beyond the empty scan's prune radius.
            clock.return_value = 280.0
            with self.assertRaisesRegex(FoodSourceBlocked, r"\(85, 64, 0\) 方向复扫仍未获食"):
                drive(make("gather_food", {"cook": False}), ex, state)


    def test_low_health_picks_up_nearby_rotten_flesh_when_no_food(self):
        for wide in (False, True):
            with self.subTest(wide=wide):
                # Same offset as the drop observed beside the snow spawn after reconnecting.
                world = FoodWorld(
                    health=8, food=5, items={"iron_sword": 1},
                    entities=[{"id": 1, "name": "item", "type": "item",
                               "item": "rotten_fleshx2", "pos": [1.6, 65, 2.5]}],
                )
                # The drop is one step up; provide a dry landing under it.
                world.blocks[(1, 64, 2)] = "stone"
                ex, state = world.session()
                gather = GatherFood.for_wide_search() if wide else make("gather_food", {})
                drive(gather, ex, state)
                self.assertEqual(gather.verify_done(state), "")
                self.assertEqual(state.count("rotten_flesh"), 2)
                self.assertEqual(best_food(state), "rotten_flesh")
                self.assertNotIn("attack", ex.acts)

    def test_low_health_prefers_normal_food_drops(self):
        world = FoodWorld(
            health=8, food=5,
            entities=[
                {"id": 1, "name": "item", "type": "item", "item": "rotten_fleshx2", "pos": [0.5, 64, 2.5]},
                {"id": 2, "name": "item", "type": "item", "item": "breadx2", "pos": [-4.5, 64, 0.5]},
            ],
        )
        ex, state = world.session()
        drive(make("gather_food", {"target_restore": 8}), ex, state)
        self.assertEqual(state.count("bread"), 2)
        self.assertEqual(state.count("rotten_flesh"), 0)

    def test_rotten_flesh_is_not_routine_stock_or_a_reason_to_leave_dry_ground(self):
        for hp, blocks in ((18, {}), (8, {(5, 64, 0): "water"})):
            with self.subTest(hp=hp):
                world = FoodWorld(
                    health=hp, food=5, blocks=blocks,
                    entities=[{"id": 1, "name": "item", "type": "item",
                               "item": "rotten_fleshx2", "pos": [5.5, 64, 0.5]}],
                )
                ex, state = world.session()
                with self.assertRaises(FoodSourceBlocked):
                    drive(GatherFood.for_wide_search(), ex, state)
                self.assertEqual(state.count("rotten_flesh"), 0)
                self.assertNotIn("move_to", ex.acts)

    def test_starts_wheat_after_advancement_and_returns_to_harvest(self):
        plots = ((1, 63, 0), (0, 63, 1), (-1, 63, 0))
        world = ProvisionWorld(
            completed=(PLANT,), items={"wheat_seeds": 3},
            blocks={**dict.fromkeys(plots, "farmland"), (0, 64, -2): "crafting_table"},
        )
        ex, state = world.session()
        with (patch("mcagent.skills.food_forage.monotonic", return_value=100.0),
              self.assertRaises(FoodSourceBlocked)):
            drive(make("gather_food", {"target_restore": 5, "cook": False}), ex, state)
        crops = {(x, y + 1, z) for x, y, z in plots}
        self.assertEqual({p for p in crops if world.blocks.get(p) == "wheat"}, crops)
        for crop in crops:
            world.block_props[crop] = {"age": 7}
        immature = (0, 64, -1)
        world.blocks[immature] = "wheat"
        world.block_props[immature] = {"age": 6}
        harvest = make("gather_food", {"target_restore": 5, "cook": False})
        with patch("mcagent.skills.food_forage.monotonic", return_value=280.0):
            drive(harvest, ex, state)
        self.assertEqual(harvest.verify_done(state), "")
        self.assertEqual(state.count("bread"), 1)
        self.assertEqual(world.block_props[immature]["age"], 6)
        self.assertEqual({world.block_props[crop]["age"] for crop in crops}, {0})

    def test_near_shore_kelp_is_dried_before_chasing_distant_prey(self):
        world = ShoreKelpWorld(
            blocks={(1, 63, 0): "kelp", (-2, 64, 0): "furnace"},
            items={"coal": 1, "stone_sword": 1}, entities=[_animal("cow", 1, (35.5, 64, 0.5))],
        )
        ex, state = world.session()
        with (patch("mcagent.skills.survival_food.time.sleep", return_value=None),
              patch("mcagent.skills.food_forage.sleep", side_effect=world.settle_pickup)):
            drive(make("gather_food", {}), ex, state)
        self.assertEqual(state.count("dried_kelp"), 1)
        self.assertNotIn("attack", ex.acts)
        self.assertNotIn("move_to", ex.acts)
        self.assertFalse(state.snapshot().get("in_water"))

    def test_shore_kelp_picks_up_from_dry_step_not_across_water(self):
        world = ShoreKelpWorld(blocks={
            (2, 63, 0): "kelp", (-3, 63, 0): "kelp",
            (-1, 63, 0): "water", (-2, 63, 0): "water",
        })
        ex, state = world.session()
        with (patch.object(ex, "dig", wraps=ex.dig) as dig,
              patch("mcagent.skills.food_forage.sleep", return_value=None)):
            drive(harvest_shore_kelp(ex, state, deadline=monotonic() + 10), ex)
        self.assertCountEqual([tuple(call.args[0]) for call in dig.call_args_list], [(2, 63, 0), (-3, 63, 0)])
        self.assertEqual([call.kwargs["collect"] for call in dig.call_args_list], [False, False])
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "move_to"], [(1.5, 64, 0.5)])
        self.assertEqual(state.count("kelp"), 1)
        self.assertFalse(state.snapshot().get("in_water"))

    def test_shore_kelp_retreats_after_slipping_on_the_last_dig(self):
        world = ShoreKelpWorld(blocks={(1, 63, 0): "kelp"})
        ex, state = world.session()
        dig = world.dig

        def slip_after_dig(*args, **kwargs):
            result = dig(*args, **kwargs)
            world.st.update(pos=[1.45, 63, 0.5], in_water=True, on_ground=False)
            return result

        with (patch.object(world, "dig", side_effect=slip_after_dig),
              self.assertRaisesRegex(Replan, "已退回干岸")):
            drive(harvest_shore_kelp(ex, state, deadline=monotonic() + 10), ex)

        self.assertEqual(ex.acts, ["dig", "move_to"])
        self.assertEqual(tuple(state.pos), (0.5, 64, 0.5))
        self.assertFalse(state.snapshot()["in_water"])

    def test_cook_only_waits_for_dry_stance_without_a_usable_station(self):
        for night in (False, True):
            with self.subTest(night=night):
                world = FoodWorld(items={"kelp": 1, "coal": 1, "furnace": 1},
                                  in_water=True, is_day=not night, time_of_day=15000 if night else 1000)
                _, state = world.session()
                memo_for(state).record_station("furnace", (18, 64, 0), dimension="overworld")
                cook = make("gather_food", {"cook": True, "hunt": False})
                self.assertIn("干燥", GatherFood.blocked(state))
                self.assertFalse(cook.can_start(state))
                state.set_status({**world.status(), "in_water": False})
                self.assertEqual(GatherFood.blocked(state), "")
                self.assertTrue(cook.can_start(state))

    def test_cook_only_can_use_known_furnace_without_moving_from_shallow_water(self):
        furnace = (1, 65, 0)
        world = FoodWorld(blocks={furnace: "furnace"}, items={"kelp": 1, "coal": 1}, in_water=True)
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace, dimension="overworld")
        voxel_cache_for(state).get_block(world, (0, 65, 0), dimension="overworld")
        voxel_cache_for(state).get_block(world, furnace, dimension="overworld")
        cook = make("gather_food", {"cook": True, "hunt": False})
        self.assertEqual(GatherFood.blocked(state), "")
        self.assertTrue(cook.can_start(state))
        with patch("mcagent.skills.survival_food.time.sleep", return_value=None):
            drive(cook, ex, state)
        self.assertEqual(state.count("dried_kelp"), 1)
        self.assertNotIn("move_to", ex.acts)

    def test_crafts_rod_and_fishes_even_if_advancement_already_done(self):
        water = (2, 63, 0)
        world = ProvisionWorld(completed=(FISH,), blocks={water: "water"},
                               items={"string": 3, "stick": 3, "crafting_table": 1})
        ex, state = world.session()
        drive(make("gather_food", {"cook": False}), ex, state)
        self.assertEqual((state.count("fishing_rod"), state.count("string"), state.count("cod")), (1, 1, 1))
        cast = next(args for op, args in world.calls if op == "use_item")
        self.assertEqual(cast["target"], {"pos": list(water)})
        self.assertEqual(cast["stop_on"], ("hurt", "death"))

    def test_failed_fishing_source_cools_without_blocking_berries(self):
        bush = (0, 64, 2)
        world = ProvisionWorld(items={"fishing_rod": 1}, blocks={bush: "sweet_berry_bush"},
                               block_props={bush: {"age": 3}})
        ex, state = world.session()
        drive(make("gather_food", {"cook": False}), ex, state)
        self.assertEqual(state.count("sweet_berries"), 3)
        world.blocks[(2, 63, 0)] = "water"
        world.block_props[bush] = {"age": 3}
        drive(make("gather_food", {"cook": False}), ex, state)
        self.assertEqual(state.count("sweet_berries"), 6)
        self.assertNotIn("use_item", ex.acts)

    def test_fishing_timeout_falls_through_to_ground_level_apples(self):
        world = ProvisionWorld(items={"fishing_rod": 1}, blocks={
            (2, 63, 0): "water", (0, 65, 2): "oak_leaves", (0, 63, 0): "oak_leaves",
        })
        ex, state = world.session()
        with patch.object(world, "use_item", side_effect=ApiError("timeout", "no bite")) as cast:
            drive(make("gather_food", {"cook": False}), ex, state)
        cast.assert_called_once()
        self.assertEqual(state.count("apple"), 1)
        self.assertEqual(world.blocks[(0, 63, 0)], "oak_leaves")

    def test_oak_leaves_disable_auto_collection_but_pick_up_ground_apple(self):
        world = ProvisionWorld(
            blocks={(0, 65, 3): "oak_leaves"},
            entities=[{"id": 1, "type": "item", "name": "item", "item": "stickx1", "pos": [-1.5, 64, 0.5]}],
        )
        ex, state = world.session()
        with patch.object(ex, "dig", wraps=ex.dig) as dig:
            drive(harvest_oak_apples(ex, state, deadline=monotonic() + 10), ex)

        dig.assert_called_once()
        self.assertIs(dig.call_args.kwargs["collect"], False)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "move_to"], [(0.5, 64, 3.5)])
        self.assertEqual(state.count("apple"), 1)
        self.assertEqual(state.count("stick"), 0)

    def test_apple_sweep_stops_after_four_empty_digs(self):
        leaves = {(x, 65, z) for x in range(-1, 2) for z in range(-1, 2) if (x, z) != (0, 0)}
        world = ProvisionWorld(blocks=dict.fromkeys(leaves, "oak_leaves"))
        ex, state = world.session()
        # Use the base fixture's empty leaf drops, without ProvisionWorld's guaranteed apple.
        with (patch.object(world, "dig", side_effect=lambda pos, *, collect, tool, stop_on:
                           FoodWorld.dig(world, pos, collect=collect, stop_on=stop_on)),
              self.assertRaises(FoodSourceBlocked)):
            drive(make("gather_food", {"cook": False}), ex, state)
        self.assertEqual(len(leaves - world.blocks.keys()), 4)
        self.assertEqual(sum(action == "dig" for action, _ in world.calls), 4)
        self.assertFalse(state.count("apple"))

    def test_apple_sweep_yields_to_water_without_swallowing_hostile_replan(self):
        for hazard in ({"in_water": True, "on_ground": False}, {"nearest_hostile": {"dist": 5}}):
            with self.subTest(hazard=hazard):
                world = ProvisionWorld(blocks={(0, 65, 1): "oak_leaves", (1, 65, 0): "oak_leaves"})
                ex, state = world.session()
                dig = world.dig

                def first_dig(pos, **kwargs):
                    result = dig(pos, **kwargs)
                    world.st.update(hazard)
                    return result

                with patch.object(world, "dig", side_effect=first_dig) as attempt:
                    if "nearest_hostile" in hazard:
                        with self.assertRaisesRegex(Replan, "近敌"):
                            drive(make("gather_food", {"cook": False}), ex, state)
                    else:
                        with self.assertRaises(FoodSourceBlocked):
                            drive(make("gather_food", {"cook": False}), ex, state)
                attempt.assert_called_once()

    def test_interrupted_cast_does_not_continue_to_berries(self):
        bush = (0, 64, 2)
        world = ProvisionWorld(items={"fishing_rod": 1}, blocks={bush: "sweet_berry_bush", (2, 63, 0): "water"},
                               block_props={bush: {"age": 3}})
        ex, state = world.session()
        with (patch.object(world, "use_item", side_effect=ApiError("interrupted", "hurt", {"cause": "hurt"})),
              self.assertRaises(Replan)):
            drive(make("gather_food", {"cook": False}), ex, state)
        self.assertEqual(world.block_props[bush]["age"], 3)

    def test_rotten_flesh_restores_regen_threshold_at_eleven_hp(self):
        world = EatingWorld({"rotten_flesh": 3}, hp=11, food=12)
        ex, state = world.session()
        self.assertEqual(best_food(state), "rotten_flesh")
        drive(make("eat_food", {}), ex, state)
        self.assertEqual(state.st["food"], 20)
        self.assertEqual(state.count("rotten_flesh"), 1)
        _, healthy = EatingWorld({"rotten_flesh": 1}, hp=18, food=17).session()
        self.assertIsNone(best_food(healthy))
        _, raw = EatingWorld({"beef": 1}, hp=11, food=12).session()
        self.assertEqual(best_food(raw), "beef")

    def test_low_health_without_food_defers_mining_and_remote_goals(self):
        for name in ("smelt_iron", "mine_diamond", "discover_structure", "decorated_pot_sherds"):
            with self.subTest(name=name):
                world = FoodWorld(health=8, food=12, items={"iron_pickaxe": 1})
                _, state = world.session()
                state.set_safety_intent(next(h for h in Safety(state.config).hazards(state) if h["kind"] == "heal"))
                planner = CampaignPlanner()
                name_choice = make(name, {})
                block_local_food(planner, state, wide=True)
                with patch.object(planner, "_select_skill", return_value=PlanDecision(name_choice, "llm", "test")):
                    decision = planner.select(state, [])
                self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))
                self.assertTrue(decision.objective_deferred)

    def test_food_scout_backoff_waits_when_survey_is_unavailable(self):
        _, state = FoodWorld(health=10, food=12, items={"iron_pickaxe": 1}).session()
        now = [1000.0]
        planner = CampaignPlanner(clock=lambda: now[0],
                                  registry={name: cls for name, cls in REGISTRY.items() if name != "survey_island"})
        block_local_food(planner, state, wide=True)
        choice = PlanDecision(make("scout_island", {"radius": 32}), "rule", "远探")
        with patch.object(planner, "_select_skill", return_value=choice):
            start = planner.select(state, [])
            self.assertEqual(start.skill.args["radius"], 12)
            now[0] += 59
            waiting = planner.select(state, [])
            self.assertIsNone(waiting.skill)
            self.assertTrue(waiting.env_stalled)
            self.assertEqual(waiting.blocked_goal_id, "gather_food")
            self.assertLessEqual(waiting.cooldown_remaining_s, 30)
            self.assertIsNone(planner.make_relocate_skill(state))
            now[0] += 1
            self.assertEqual(planner.select(state, []).skill.args["radius"], 12)

    def test_critical_food_gate_preserves_local_scout_and_prefers_shelter_at_night(self):
        world = FoodWorld(health=10, food=12, items={"iron_pickaxe": 1, "dirt": 8})
        _, state = world.session()
        planner = CampaignPlanner()
        block_local_food(planner, state)
        local = make("scout_island", {"radius": 24})
        with patch.object(planner, "_select_skill", return_value=PlanDecision(local, "rule", "短迁")):
            self.assertIs(planner.select(state, []).skill, local)
        world.st.update(is_day=False, time_of_day=15000)
        state.set_status(world.status())
        with patch.object(planner, "_select_skill",
                          return_value=PlanDecision(make("mine_diamond", {}), "llm", "mine")):
            self.assertEqual(planner.select(state, []).skill.name, "night_shelter")

    def test_food_source_reopens_from_displacement_or_low_health_timeout(self):
        for moved, elapsed, wakes in ((15.9, 6, False), (16, 6, True), (0, 119, False), (0, 120, True)):
            with self.subTest(moved=moved, elapsed=elapsed):
                world = FoodWorld(health=12, food=12)
                _, state = world.session()
                now = [1000.0]
                planner = CampaignPlanner(clock=lambda: now[0])
                block_local_food(planner, state)
                now[0] += elapsed
                world.st["pos"][0] += moved
                state.set_status(world.status())
                planner.rules.refresh_environment_blocks(state)
                self.assertEqual(planner.rules.environment_block(make("gather_food", {}).goal) is None, wakes)

    def test_dusk_gather_stops_if_carried_berries_already_cover_the_reserve(self):
        world = FoodWorld(items={"stone_sword": 1, "bread": 2, "sweet_berries": 2},
                          time_of_day=11000, entities=[_animal("cow", 1, (2.5, 64, 0.5))])
        ex, state = world.session()
        planner = CampaignPlanner()
        choice = PlanDecision(make("smelt_iron", {}), "rule", "mine")
        gather = planner._apply_pre_mine_food_gate(state, choice).skill
        self.assertEqual(gather.name, "gather_food")
        self.assertTrue(gather.args["hunt"])

        # Berries picked up after planning bring the carried reserve from 14 to 16.
        world.items["sweet_berries"] += 1
        state.set_inventory(world.inventory())
        drive(gather, ex, state)

        self.assertEqual(state.count("sweet_berries"), 3)
        self.assertNotIn("attack", ex.acts)
        self.assertIs(planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_daytime_food_below_one_day_precedes_mine_even_when_well_fed(self):
        world = FoodWorld(items={"stone_pickaxe": 1, "stone_sword": 1, "bread": 3, "wheat_seeds": 1},
                          blocks={(2, 63, 0): "farmland"})
        _, state = world.session()
        planner = CampaignPlanner()
        choice = PlanDecision(make("smelt_iron", {}), "rule", "mine")
        with patch.object(planner, "_select_skill", return_value=choice):
            self.assertEqual(planner.select(state, []).skill.name, "gather_food")
            world.items["bread"] = 4
            state.set_inventory(world.inventory())
            self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")


if __name__ == "__main__":
    unittest.main()
