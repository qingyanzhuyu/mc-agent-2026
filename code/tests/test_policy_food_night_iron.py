"""Offline regressions for first-iron food gating and night gear priorities."""
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOALS
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.planner.skill_choice import validate_choice
from mcagent.runtime import EnvBlocked
from mcagent.skills import REGISTRY, base, make
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class FoodAndNightIronTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))
        self.now = 0.0
        self.planner = CampaignPlanner(strategy="legacy", clock=lambda: self.now)

    def food_gate(self, *, food=20, hp=20, items=None, skill="smelt_iron", food_blocked=True):
        world = GridWorld(items={"stone_sword": 1, "stone_pickaxe": 1, **(items or {})})
        world.st.update(is_day=True, food=food, health=hp)
        _, state = world.session()
        if food_blocked:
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

    def test_first_iron_fast_path_remains_until_both_advancement_and_pickaxe(self):
        for smelted, items in ((False, {"iron_pickaxe": 1}), (True, {})):
            with self.subTest(smelted=smelted):
                if smelted:
                    self.planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
                _, state, choice = self.food_gate(food=14, hp=16, items=items, food_blocked=False)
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

    def test_food_gathering_precedes_scout_for_hurt_post_iron_hungry_and_deep_mining(self):
        for food, hp, skill, smelted in (
            (14, 15, "smelt_iron", False),
            (14, 15, "smelt_iron", True),
            (14, 20, "smelt_iron", True),
            (13, 20, "smelt_iron", False),
            (19, 20, "mine_diamond", True),
        ):
            with self.subTest(food=food, hp=hp, skill=skill, smelted=smelted):
                completed = self.planner.rules.completed_advancements
                completed.clear()
                if smelted:
                    completed.add("minecraft:story/smelt_iron")
                items = {"iron_pickaxe": 1} if smelted else {}
                if food < 14:
                    items["bread"] = 1  # Five restore is not enough for the iron provision gate.
                _, state, choice = self.food_gate(food=food, hp=hp, skill=skill, items=items, food_blocked=False)
                decision = self.planner._apply_pre_mine_food_gate(state, choice)
                self.assertEqual(decision.skill.name, "gather_food")

    def test_diamond_food_gate_accepts_full_stats_or_food_with_good_health(self):
        for food, hp, items in ((20, 20, {}), (17, 14, {"bread": 1})):
            with self.subTest(food=food, hp=hp):
                _, state, choice = self.food_gate(
                    food=food, hp=hp, items=items, skill="mine_diamond", food_blocked=False,
                )
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_low_food_and_deep_mining_fail_open_after_one_blocked_food_scout(self):
        for food, skill in ((13, "smelt_iron"), (19, "mine_diamond")):
            with self.subTest(food=food, skill=skill):
                self.now += 600
                world, state, choice = self.food_gate(food=food, skill=skill, items={
                    "iron_pickaxe": 1, "cooked_beef": 1,
                })
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)
                del world.items["cooked_beef"]
                state.set_inventory(world.inventory())
                self.assertEqual(self.planner._apply_pre_mine_food_gate(state, choice).skill.name, "scout_island")
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, choice), choice)

    def test_hunt_dispatch_requires_dry_ground(self):
        world, state, mining = self.food_gate(food=13, food_blocked=False)
        hunt = make("gather_food", {"hunt": True})
        self.assertEqual(self.planner.rules.choose_proactive_survival(state).skill.name, hunt.name)

        for unsafe in (
            {"in_water": True, "on_ground": False},
            {"in_water": True},
            {"submerged": True},
            {"in_lava": True},
            {"on_fire": True},
            {"on_ground": False},
        ):
            with self.subTest(unsafe=unsafe):
                state.set_status({**world.status(), **unsafe})
                self.assertIsNone(self.planner.rules.choose_proactive_survival(state))
                self.assertIs(self.planner._apply_pre_mine_food_gate(state, mining), mining)
                self.assertFalse(hunt.can_start(state))

    def test_model_can_select_cooking_but_not_hunting_while_wet(self):
        _, state, _ = self.food_gate(food=13, items={"beef": 1, "coal": 1, "furnace": 1},
                                     food_blocked=False)
        state.set_status({**state.snapshot(), "in_water": True, "on_ground": False})
        selected = self.planner.rules.choose_proactive_survival(state).skill
        self.assertEqual(selected.name, "gather_food")
        self.assertIs(selected.args["hunt"], False)
        for hunt in (False, True):
            with self.subTest(hunt=hunt):
                ok, errors = validate_choice({"skill": "gather_food", "args": {"hunt": hunt}}, state)
                self.assertIs(ok, not hunt, errors)

    def test_planting_requires_dry_ground(self):
        world = GridWorld(items={"wheat_seeds": 1, "stone_hoe": 1})
        _, state = world.session()
        self.assertFalse(PlantSeed.blocked(state))
        for unsafe in ({"in_water": True}, {"submerged": True}, {"on_ground": False}):
            with self.subTest(unsafe=unsafe):
                state.set_status({**world.status(), **unsafe})
                self.assertTrue(PlantSeed.blocked(state))

    def test_planting_suspends_if_water_entered_after_dispatch_and_wakes_on_same_cell_landing(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "stone"}, items={"stone_hoe": 1})
        world.queue("advancements", {"ready": True, "advancements": []})
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill=PlantSeed.name)
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, PlantSeed)

        world.st.update(in_water=True, on_ground=False)
        with self.assertRaises(EnvBlocked) as raised:
            drive(skill, ex, state)
        planner.record_environment_block(skill, raised.exception, state)
        self.assertIsNone(planner.select(state, []).skill)
        self.assertEqual(ex.acts, [])

        world.st.update(in_water=False, on_ground=True)
        state.set_status(world.status())
        self.assertIsInstance(planner.select(state, []).skill, PlantSeed)

    def test_night_crafts_first_pick_then_equips_shield_boots_and_chestplate_before_mining(self):
        class GearWorld(ScriptedWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for row in inv["items"]:
                    if row["name"] == "iron_pickaxe":
                        row["durability"] = [250, 250]
                return inv

        world = GearWorld(pos=(0.5, 40.0, 0.5), blocks={(1, 40, 0): "crafting_table"}, items={
            "stone_pickaxe": 1, "stone_sword": 1, "oak_log": 2, "iron_ingot": 3,
            "furnace": 1, "coal": 4, "cooked_beef": 1,
        })
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
        ex, state = world.session()
        table = {"blocks": [{"name": "crafting_table", "pos": [1, 40, 0]}]}
        world.queue("find_blocks", *[table] * 4)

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
                    craft("iron_boots", {"iron_ingot": 4}),
                    craft("iron_chestplate", {"iron_ingot": 8}))
        for index, item in enumerate(("iron_pickaxe", "shield", "iron_boots", "iron_chestplate")):
            if index == 1:
                world.items["iron_ingot"] += 14  # next furnace output
                state.set_inventory(world.inventory())
            decision = self.planner.select(state, [])
            self.assertIsNotNone(decision.skill, decision.reason)
            selected = decision.skill
            self.assertEqual((selected.name, selected.args["item"]), ("craft_iron_gear", item), decision.reason)
            drive(selected, ex, state)
            self.assertEqual(state.count(item), 1)
        world.assert_exhausted()
        equips = [(args["item"], args["slot"]) for op, args in world.calls if op == "equip"]
        self.assertEqual(equips, [("shield", "off-hand"), ("iron_boots", "feet"), ("iron_chestplate", "torso")])
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=40, lowest_pos=(0, 40, 0))
        self.assertEqual(self.planner.select(state, []).skill.name, "mine_diamond")
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual(state.count("bucket"), 0)

    def test_night_stone_fallback_uses_remaining_stock_after_ore_cooldown(self):
        for pick in ("stone_pickaxe", "iron_pickaxe"):
            with self.subTest(pick=pick):
                make("smelt_iron", {}).mark_failed(cooldown_s=60)
                make("mine_diamond", {}).mark_failed(cooldown_s=60)
                world = GridWorld(items={pick: 1, "furnace": 1, "coal": 4, "cobblestone": 57})
                world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
                _, state = world.session()
                for deepslate, want in ((23, None), (7, None), (6, 1), (0, 7)):
                    with self.subTest(deepslate=deepslate):
                        world.items["cobbled_deepslate"] = deepslate
                        state.set_inventory(world.inventory())
                        selected = self.planner.rules._choose_night_mining_skill(state)
                        if want is None or pick == "stone_pickaxe":
                            self.assertIsNone(selected)
                        else:
                            self.assertEqual((selected.skill.name, selected.skill.args["count"]), ("mine_stone", want))
                world.items["cobblestone"] = 20
                state.set_inventory(world.inventory())
                selected = self.planner.rules._choose_night_mining_skill(state)
                self.assertEqual((selected.skill.name, selected.skill.args["count"]), ("mine_stone", 12))

    def test_no_startable_ranked_goal_caps_routine_scout_in_same_chunk(self):
        goal = next(g for g in GOALS if g.id == "use_lodestone")
        registry = {name: REGISTRY[name] for name in (goal.skill, "craft_iron_gear", "scout_island")}
        planner = RulePlanner(registry, ledger=(goal,), clock=lambda: self.now)
        world = GridWorld(items={"stone_pickaxe": 1, "crafting_table": 1})
        world.st.update(is_day=True, time_of_day=1000)
        _, state = world.session()

        def choose_at(x):
            world.st["pos"][0] = x
            state.set_status(world.status())
            return planner.choose(state)

        for x in (0.5, 1.5):
            decision = choose_at(x)
            self.assertTrue(decision.routine_fallback, decision.reason)
            self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 36))

        for x in (2.5, 15.5):
            decision = choose_at(x)
            self.assertIsNone(decision.skill)
            self.assertTrue(decision.env_stalled)
            self.assertEqual(decision.blocked_goal_id, goal.id)

        self.assertTrue(choose_at(16.5).routine_fallback)
        self.assertIsNone(choose_at(15.5).skill)

        world.items.update(compass=1, lodestone=1)
        state.set_inventory(world.inventory())
        decision = planner.choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, goal.skill)

    def test_explicit_nether_supply_can_mine_above_night_stock_cap(self):
        world = GridWorld(items={"diamond_pickaxe": 1, "cobblestone": 80, "obsidian": 10,
                                 "flint_and_steel": 1, "shield": 1, "cooked_beef": 24})
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000)
        _, state = world.session()
        state.set_inventory({**world.inventory(), "armor": {
            slot: {"name": item, "count": 1} for slot, item in (
                ("head", "iron_helmet"), ("chest", "iron_chestplate"),
                ("legs", "iron_leggings"), ("feet", "golden_boots"),
            )
        }})
        skill, reason, _ = self.planner.rules._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertEqual(skill.name, "mine_stone", reason)

    def test_dusk_only_crafts_at_safe_surface_distance(self):
        world = GridWorld(items={"stone_pickaxe": 1, "iron_ingot": 3, "stick": 2})
        world.st.update(is_day=True, time_of_day=12600, nearest_hostile={"name": "zombie", "dist": 11.5})
        _, state = world.session()
        decision = self.planner.select(state, [])
        self.assertEqual(decision.skill.name, "night_shelter")
        world.st["nearest_hostile"]["dist"] = 12.0
        state.set_status(world.status())
        selected = self.planner.select(state, []).skill
        self.assertEqual(selected.name, "craft_iron_gear")
        self.assertEqual(selected.args["item"], "iron_pickaxe")
