"""Offline regressions for first-iron food gating and night gear priorities."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.runtime import EnvBlocked
from mcagent.skills import base, make
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class FoodAndNightIronTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))
        self.now = 0.0
        self.planner = CampaignPlanner(strategy="legacy", clock=lambda: self.now)

    def food_gate(self, *, food=20, hp=20, items=None, skill="smelt_iron"):
        world = GridWorld(items={"stone_sword": 1, "stone_pickaxe": 1, **(items or {})})
        world.st.update(is_day=True, food=food, health=hp)
        _, state = world.session()
        self.planner.record_environment_block(
            make("gather_food", {"target_restore": 16, "cook": True}),
            EnvBlocked("无动物", missing_predicate="food_source", searched_volume="nearby", wake_on="chunk_moved"),
            state,
        )
        choice = PlanDecision(make(skill, {"count": 4}), "rule", "test")
        return world, state, choice

    def test_full_food_and_health_go_straight_to_first_iron(self):
        _, state, choice = self.food_gate()
        for now in (0, 30, 60, 300, 600):
            self.now = now
            self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_well_fed_but_hurt_gets_at_most_one_short_scout_per_ten_minutes(self):
        _, state, choice = self.food_gate(food=14, hp=15)
        scout = self.planner._apply_pre_mine_food_gate(state, choice).skill
        self.assertEqual((scout.name, scout.args["radius"]), ("scout_island", 12))
        for now in (0, 300, 599):
            self.now = now
            self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)
        self.now = 600
        self.assertEqual(self.planner._apply_pre_mine_food_gate(state, choice).skill.name, "scout_island")

    def test_nearby_food_options_avoid_blind_scout_on_first_iron(self):
        for items in ({"bread": 1}, {"wheat": 3}, {"fishing_rod": 1}):
            with self.subTest(items=items):
                _, state, choice = self.food_gate(food=14, hp=15, items=items)
                if "fishing_rod" in items:
                    memo_for(state).record_seen("water", "water", (4, 64, 0))
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_hunger_and_diamond_descent_require_food_reserve(self):
        for food, skill in ((13, "smelt_iron"), (20, "mine_diamond")):
            with self.subTest(food=food, skill=skill):
                self.now += 600
                world, state, choice = self.food_gate(food=food, skill=skill, items={"iron_pickaxe": 1})
                self.assertEqual(self.planner._apply_pre_mine_food_gate(state, choice).skill.name, "scout_island")
                self.assertIsNone(self.planner._apply_pre_mine_food_gate(state, choice).skill)
                world.items["cooked_beef"] = 1
                state.set_inventory(world.inventory())
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_night_crafts_and_wears_gear_in_order_before_resuming_mining(self):
        world = ScriptedWorld(pos=(0.5, 40.0, 0.5), blocks={(1, 40, 0): "crafting_table"}, items={
            "stone_pickaxe": 1, "stone_sword": 1, "oak_log": 2, "iron_ingot": 3,
            "furnace": 1, "coal": 4, "cooked_beef": 1,
        })
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000,
                        nearest_hostile={"name": "zombie", "dist": 9.5})
        ex, state = world.session()
        table = {"blocks": [{"name": "crafting_table", "pos": [1, 40, 0]}]}
        world.queue("find_blocks", table, table, table, table)

        def craft(item, consumes, output=1):
            def apply(fixture, **request):
                self.assertEqual(request["item"], item)
                for name, amount in consumes.items():
                    self.assertGreaterEqual(fixture.items.get(name, 0), amount)
                    fixture.items[name] -= amount
                fixture.items[item] = fixture.items.get(item, 0) + output
                return {"crafted": item}
            return apply

        planks = craft("oak_planks", {"oak_log": 1}, 4)
        world.queue("craft", planks, craft("stick", {"oak_planks": 2}, 4),
                    craft("iron_pickaxe", {"iron_ingot": 3, "stick": 2}),
                    planks, craft("shield", {"iron_ingot": 1, "oak_planks": 6}),
                    craft("iron_boots", {"iron_ingot": 4}), craft("bucket", {"iron_ingot": 3}))
        for item in ("iron_pickaxe", "shield", "iron_boots", "bucket"):
            if item == "shield":
                world.items["iron_ingot"] += 8  # next furnace output
                state.set_inventory(world.inventory())
            selected = self.planner.select(state, []).skill
            self.assertEqual(selected.name, "craft_iron_gear")
            self.assertEqual(selected.args["item"], item)
            drive(selected, ex, state)
            self.assertEqual(state.count(item), 1)
        world.assert_exhausted()
        equips = [(args["item"], args["slot"]) for op, args in world.calls if op == "equip"]
        self.assertEqual(equips, [("shield", "off-hand"), ("iron_boots", "feet")])
        self.assertEqual(self.planner.select(state, []).skill.name, "mine_diamond")

    def test_dusk_only_crafts_at_safe_surface_distance(self):
        world = GridWorld(items={"stone_pickaxe": 1, "iron_ingot": 3, "stick": 2})
        world.st.update(is_day=True, time_of_day=11900, nearest_hostile={"name": "zombie", "dist": 9.5})
        _, state = world.session()
        decision = self.planner.select(state, [])
        self.assertNotEqual(decision.skill.name, "craft_iron_gear")
        world.st["nearest_hostile"]["dist"] = 10
        state.set_status(world.status())
        selected = self.planner.select(state, []).skill
        self.assertEqual(selected.name, "craft_iron_gear")
        self.assertEqual(selected.args["item"], "iron_pickaxe")
