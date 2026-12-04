import unittest

from mcagent.loop.goals import GOAL_MAP, effective_goal_cost, rank_actionable_goals, resolve_active_goals
from mcagent.loop.policy import RulePlanner
from mcagent.loop.side_goal_prep import dynamic_supplies
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import State
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for


HONEY = "safely_harvest_honey"
BOOTS = "walk_on_powder_snow_with_leather_boots"
PARROT = "spyglass_at_parrot"
BOOKSHELF = "read_power_of_chiseled_bookshelf"
GOLEM = "summon_iron_golem"
CRAFTER = "crafters_crafting_crafters"
DIAMOND = {"minecraft:story/mine_diamond", "minecraft:story/iron_tools", "minecraft:story/smelt_iron"}


class SideGoalPrepTests(unittest.TestCase):
    def setUp(self):
        self.state = State()
        self.state.set_status(dict(ready=True, alive=True, dimension="overworld", pos=[0.5, 64, 0.5],
                                   health=20, food=20, on_ground=True, is_day=True, armor_points=8))
        self.memo = memo_for(self.state)

    def stock(self, **items):
        self.state.set_inventory({"items": [{"name": name, "count": n} for name, n in items.items()],
                                  "empty_slots": 12})

    def expand(self, goal):
        planner = RulePlanner(target_goal=goal)
        planner.completed_advancements.update(DIAMOND)
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertIsNotNone(skill, reason)
        return skill

    def menu(self, *goals):
        candidates, _ = collect_objective_candidates(
            self.state, ledger=tuple(GOAL_MAP[g] for g in goals), completed_advs=DIAMOND,
        )
        return {candidate.goal_id: candidate for candidate in candidates}

    def test_honey_sand_glass_bottles_and_remaining_cost(self):
        self.memo.record_landmark("bee_nest", (10, 65, 0))
        voxel_cache_for(self.state).ingest_find_blocks(
            {"blocks": [{"name": "red_sand", "pos": [12, 64, 0]}]}, dimension="overworld",
        )
        base = dict(diamond_pickaxe=1, oak_log=8, stick=3, coal=2, furnace=1, crafting_table=1)
        previous = float("inf")
        for materials, name in (({}, "gather_sand"), ({"sand": 3}, "smelt_glass"),
                                ({"glass": 3}, "harvest_honey_wax"),
                                ({"glass_bottle": 1}, "harvest_honey_wax")):
            with self.subTest(materials=materials):
                self.stock(**(base | materials))
                self.assertEqual(self.expand(HONEY).name, name)
                candidate = self.menu(HONEY)[HONEY]
                self.assertLess(candidate.est_remaining_cost_s, previous)
                previous = candidate.est_remaining_cost_s

    def test_honey_waits_for_sand_evidence_not_just_a_bee_nest(self):
        self.memo.record_landmark("bee_nest", (10, 65, 0))
        self.memo.record_landmark("beach", (80, 64, 0))
        self.memo.record_landmark("ocean", (14, 64, 0))
        self.memo.mark_unreachable((14, 64, 0), dimension="overworld", category="landmark", cooldown_s=120)
        self.stock(diamond_pickaxe=1, oak_log=8, stick=3, coal=2, furnace=1, crafting_table=1)

        self.assertEqual(dynamic_supplies(HONEY, self.state), ())
        planner = RulePlanner(target_goal=HONEY)
        planner.completed_advancements.update(DIAMOND)
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertIsNone(skill, reason)

        self.memo.record_biome("frozen_river", pos=(18, 64, 0))
        self.assertEqual(self.expand(HONEY).name, "gather_sand")

    def test_powder_snow_uses_nearby_cows_not_a_blind_hunt(self):
        self.memo.record_landmark("powder_snow", (9, 64, 0))
        kit = dict(iron_sword=1, diamond_pickaxe=1, crafting_table=1)
        self.stock(**kit)
        self.assertNotIn(BOOTS, self.menu(BOOTS))
        self.memo.record_objective_entities(self.state.world_scope(), [
            {"id": 7, "name": "cow", "type": "animal", "health": 10, "pos": [5, 64, 0.5]},
            {"id": 8, "name": "cow", "type": "animal", "health": 10, "pos": [7, 64, 0.5]},
        ])
        skill = self.expand(BOOTS)
        self.assertEqual((skill.name, skill.args["count"]), ("gather_leather", 4))
        self.stock(**kit, leather=4)
        self.assertEqual(self.expand(BOOTS).name, "biome_quick_action")

    def test_parrot_uses_held_copper_and_amethyst(self):
        self.memo.record_biome("jungle", pos=(100, 64, 0))
        self.stock(copper_ingot=2, amethyst_shard=1, crafting_table=1, diamond_pickaxe=1)
        self.assertIn(PARROT, self.menu(PARROT, "prep_spyglass"))
        skill = self.expand(PARROT)
        self.assertEqual((skill.name, skill.args["target"]), ("spyglass_observe", "prepare"))

    def test_spyglass_prep_uses_known_copper_then_smelts_at_a_stocked_furnace(self):
        self.state.set_status({**self.state.st, "pos": [0.5, 40, 0.5]})
        self.memo.record_seen("copper_ore", "copper_ore", (2, 40, 0))
        self.memo.record_landmark("amethyst_geode", (4, 36, 0))
        self.memo.record_biome("jungle", pos=(30, 64, 0))
        kit = dict(diamond_pickaxe=1, coal=1, furnace=2, crafting_table=1)
        self.stock(**kit)
        self.assertIn(PARROT, self.menu(PARROT, "prep_spyglass"))
        self.assertEqual(self.expand(PARROT).name, "gather_raw_copper")
        self.stock(**kit, raw_copper=2)
        self.assertEqual(self.expand(PARROT).name, "smelt_copper")

    def test_crafter_waits_for_known_redstone_not_a_blind_deep_mine(self):
        kit = dict(diamond_pickaxe=1, crafter=1, hopper=1, iron_ingot=5,
                   dropper=1, lever=1, crafting_table=2)
        self.stock(**kit)
        self.assertNotIn(CRAFTER, self.menu(CRAFTER))
        self.memo.record_seen("redstone_ore", "deepslate_redstone_ore", (2, 64, 0))
        candidate = self.menu(CRAFTER)[CRAFTER]
        self.assertTrue(candidate.side_trip)
        skill = self.expand(CRAFTER)
        self.assertEqual((skill.name, skill.args["count"]), ("gather_redstone", 2))
        self.stock(**kit, redstone=2)
        self.assertEqual(self.expand(CRAFTER).name, "crafter_chain")
        self.assertLess(self.menu(CRAFTER)[CRAFTER].est_remaining_cost_s, candidate.est_remaining_cost_s)

    def test_crafter_can_gather_redstone_then_smelt_only_the_available_raw_iron(self):
        kit = dict(iron_pickaxe=1, iron_ingot=10, raw_iron=2, furnace=1, coal=1,
                   oak_log=12, cobblestone=16)
        self.stock(**kit)
        self.memo.record_seen("redstone_ore", "redstone_ore", (15, 64, 0))
        steps = dynamic_supplies(CRAFTER, self.state)
        self.assertIn("gather_redstone", {skill for _, skill, _ in steps})
        self.stock(**kit, redstone=6)
        skill = self.expand(CRAFTER)
        self.assertEqual((skill.name, skill.args["count"]), ("smelt_iron", 2))
        self.stock(**{**kit, "iron_ingot": 12, "raw_iron": 0}, redstone=6)
        self.assertEqual(dynamic_supplies(CRAFTER, self.state), ())

    def test_lodestone_collects_only_the_missing_compass_dust_then_attunes(self):
        kit = dict(iron_pickaxe=1, iron_ingot=4, lodestone=1, crafting_table=1)
        goal = GOAL_MAP["use_lodestone"]
        self.stock(**kit)
        no_progress = {goal.id: {"episodes": 4, "hits": 0}}
        self.assertNotIn(goal.id, self.menu(goal.id))
        self.memo.record_seen("redstone_ore", "redstone_ore", (15, 64, 0))
        skill = self.expand(goal.id)
        self.assertEqual((skill.name, skill.args["count"]), ("gather_redstone", 1))
        self.assertLess(effective_goal_cost(goal, no_progress, state=self.state), 100)
        self.stock(**kit, redstone=1)
        self.assertEqual(self.expand(goal.id).name, "attune_lodestone")
        self.stock(**{**kit, "iron_ingot": 3})
        self.assertNotIn(goal.id, self.menu(goal.id))

    def test_betsy_uses_local_arrow_batch_and_near_ready_cost_without_skeleton(self):
        self.stock(iron_pickaxe=1, flint=1, feather=1, stick=2, string=2, iron_ingot=1)
        goal = GOAL_MAP["ol_betsy"]
        skill = self.expand(goal.id)
        self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "arrow"))
        self.assertEqual(effective_goal_cost(goal, {goal.id: {"episodes": 4, "hits": 0}}, state=self.state), 35)

    def test_ranged_roots_use_witnessed_string_without_a_shoot_arrow_prerequisite(self):
        self.memo.record_landmark("mineshaft", (4, 64, 0))
        self.stock(iron_pickaxe=1, iron_sword=1, arrow=1, target=1, stick=4, oak_log=8,
                   crafting_table=1, iron_ingot=2)
        for goal in ("shoot_arrow", "ol_betsy", "bullseye"):
            with self.subTest(goal=goal):
                self.assertEqual(self.expand(goal).name, "gather_string")

    def test_bullseye_with_crossbow_only_prepares_missing_target_material(self):
        kit = dict(diamond_pickaxe=1, crossbow=1, arrow=1, hay_block=1, crafting_table=1)
        self.stock(**kit)
        self.assertNotIn("bullseye", self.menu("bullseye"))
        self.memo.record_seen("redstone_ore", "redstone_ore", (2, 64, 0))
        self.assertEqual(self.expand("bullseye").name, "gather_redstone")
        self.stock(**kit, redstone=4)
        self.assertEqual(self.expand("bullseye").name, "hit_bullseye")

    def test_bullseye_wheat_supply_orders_arrows_redstone_then_hay(self):
        kit = dict(bow=1, flint=1, feather=1, stick=2, wheat=9, iron_pickaxe=1, crafting_table=1)
        arrows = ("arrow|spectral_arrow|tipped_arrow>=1", "craft_gear", (("item", "arrow"),))
        redstone = ("redstone>=4", "gather_redstone", (("count", 4),))
        hay = ("hay_block>=1", "craft_gear", (("item", "hay_block"),))
        self.stock(**kit)
        self.assertEqual(dynamic_supplies("bullseye", self.state), ())
        self.memo.record_seen("redstone_ore", "redstone_ore", (4, 64, 0))
        self.assertEqual(dynamic_supplies("bullseye", self.state), (arrows, redstone, hay))
        skill = self.expand("bullseye")
        self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "arrow"))
        self.stock(**{**kit, "flint": 0, "feather": 0, "stick": 1}, arrow=4)
        self.assertEqual(dynamic_supplies("bullseye", self.state), (redstone, hay))
        self.assertEqual(self.expand("bullseye").name, "gather_redstone")

        self.stock(**kit, redstone=4)
        self.assertEqual(dynamic_supplies("bullseye", self.state), (arrows, hay))
        self.assertEqual(self.expand("bullseye").name, "hit_bullseye")
        self.stock(**{**kit, "wheat": 0}, arrow=4, redstone=4, hay_block=1)
        self.assertEqual(dynamic_supplies("bullseye", self.state), ())

    def test_bullseye_does_not_schedule_partial_supplies_for_an_incomplete_recipe(self):
        kit = dict(bow=1, flint=1, feather=1, stick=2, wheat=9, iron_pickaxe=1)
        self.memo.record_seen("redstone_ore", "redstone_ore", (4, 64, 0))
        for change in ({"wheat": 8}, {"feather": 0}, {"iron_pickaxe": 0}):
            with self.subTest(change=change):
                self.stock(**{**kit, **change})
                self.assertEqual(dynamic_supplies("bullseye", self.state), ())

    def test_bookshelf_has_no_portal_chain_but_still_requires_a_comparator(self):
        self.assertEqual([goal.id for goal in resolve_active_goals(target_goal=BOOKSHELF)], [BOOKSHELF])
        kit = dict(oak_planks=12, book=1, crafting_table=1, diamond_pickaxe=1)
        self.stock(**kit)
        self.assertNotIn(BOOKSHELF, self.menu(BOOKSHELF))
        self.stock(**kit, comparator=1)
        self.assertEqual(self.expand(BOOKSHELF).name, "read_chiseled_bookshelf")
        self.assertIn(BOOKSHELF, self.menu(BOOKSHELF))

    def test_golem_uses_spare_iron_and_pumpkin_without_a_new_iron_goal(self):
        self.stock(iron_ingot=36, diamond_pickaxe=1, iron_pickaxe=1, shield=1, water_bucket=1,
                   iron_helmet=1, crafting_table=1, pumpkin=1, shears=1)
        plan, = rank_actionable_goals(self.state, (GOAL_MAP[GOLEM],), completed_advs=DIAMOND)
        self.assertEqual([node.id for node in plan.chain], [GOLEM])
        self.assertEqual(self.expand(GOLEM).name, "summon_iron_golem")

    def test_golem_can_smelt_stocked_iron_to_pay_for_shears_but_not_prospect(self):
        kit = dict(iron_ingot=36, diamond_pickaxe=1, shield=1, water_bucket=1, iron_helmet=1,
                   crafting_table=1, pumpkin=1, furnace=1, coal=1)
        self.stock(**kit)
        self.assertNotIn(GOLEM, self.menu(GOLEM))
        self.stock(**kit, raw_iron=2)
        skill = self.expand(GOLEM)
        self.assertEqual((skill.name, skill.args["count"]), ("smelt_iron", 2))

    def test_does_not_plan_blind_rare_material_searches(self):
        self.stock(diamond_pickaxe=1, oak_log=8, crafting_table=1)
        self.assertEqual(self.menu("make_sign_glow", "netherite_armor"), {})
