"""Local food supply, emergency eating and departure policy regressions."""
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.loop.starter_skills import best_food
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.food_forage import harvest_oak_apples
from mcagent.skills.survival_food import FoodSourceBlocked
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import reset_all_world_memos
from test_low_hp_eating import _FoodWorld as EatingWorld
from test_sprint1_survival_food import FoodWorld, _animal
from test_survival import FISH, PLANT, progress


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


class FoodFallbackTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_starts_wheat_after_advancement_and_returns_to_harvest(self):
        plots = ((1, 63, 0), (0, 63, 1), (-1, 63, 0))
        world = ProvisionWorld(
            completed=(PLANT,), items={"wheat_seeds": 3},
            blocks={**dict.fromkeys(plots, "farmland"), (0, 64, -2): "crafting_table"},
        )
        ex, state = world.session()
        with self.assertRaises(FoodSourceBlocked):
            drive(make("gather_food", {"target_restore": 5, "cook": False}), ex, state)
        crops = {(x, y + 1, z) for x, y, z in plots}
        self.assertEqual({p for p in crops if world.blocks.get(p) == "wheat"}, crops)
        for crop in crops:
            world.block_props[crop] = {"age": 7}
        immature = (0, 64, -1)
        world.blocks[immature] = "wheat"
        world.block_props[immature] = {"age": 6}
        harvest = make("gather_food", {"target_restore": 5, "cook": False})
        drive(harvest, ex, state)
        self.assertEqual(harvest.verify_done(state), "")
        self.assertEqual(state.count("bread"), 1)
        self.assertEqual(world.block_props[immature]["age"], 6)
        self.assertEqual({world.block_props[crop]["age"] for crop in crops}, {0})

    def test_near_shore_kelp_is_dried_before_chasing_distant_prey(self):
        world = FoodWorld(
            blocks={(1, 63, 0): "water", (2, 63, 0): "kelp", (-2, 64, 0): "furnace"},
            items={"coal": 1, "stone_sword": 1}, entities=[_animal("cow", 1, (35.5, 64, 0.5))],
        )
        ex, state = world.session()
        with patch("mcagent.skills.survival_food.time.sleep", return_value=None):
            drive(make("gather_food", {}), ex, state)
        self.assertEqual(state.count("dried_kelp"), 1)
        self.assertNotIn("attack", ex.acts)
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
                world = FoodWorld(health=10, food=12, items={"iron_pickaxe": 1})
                _, state = world.session()
                planner = CampaignPlanner()
                name_choice = make(name, {})
                planner.record_environment_block(
                    make("gather_food", {}),
                    EnvBlocked("无近场食源", missing_predicate="food_source", searched_volume="nearby", wake_on="food_source_moved"),
                    state,
                )
                with patch.object(planner, "_select_skill", return_value=PlanDecision(name_choice, "llm", "test")):
                    decision = planner.select(state, [])
                self.assertIsNone(decision.skill)
                self.assertTrue(decision.objective_deferred)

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
