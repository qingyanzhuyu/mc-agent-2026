"""P6 标靶契约。射击回执、扣弹与真实进度分别由用例控制。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP, effective_goal_cost, rank_actionable_goals
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import CraftGear
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.recipes import RECIPES
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.target import HitBullseye, bullseye_kit_ready, bullseye_preparation_ready
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for


_TARGET = (32, 64, 0)
_TABLE = (0, 64, 2)
_ADV = "minecraft:adventure/bullseye"


def _find(*matches):
    return {"blocks": [{"name": name, "pos": list(pos)} for name, pos in matches]}


def _progress(done=False):
    return {"ready": True, "advancements": [{"id": _ADV, "status": "completed"}] if done else []}


def _fire(world, *, pos, weapon, **kwargs):
    world.items["arrow"] -= 1
    return {"fired": True, "aim": {"predicted_miss": 0.0}}


class TargetWorld(ScriptedWorld):
    def __init__(self, *, items=None, target=_TARGET):
        ground = {(x, 63, z): "stone" for x in range(-34, 35) for z in range(-2, 3)}
        if target is not None:
            ground[target] = "target"
        super().__init__(blocks=ground, items={"bow": 1, "arrow": 2} if items is None else items)
        self.st["dimension"] = "overworld"

    def session(self):
        ex, state = super().session()
        # Model the earlier nearby observation; run still has to recheck the target.
        seen = _find(*((name, pos) for pos, name in self.blocks.items() if name == "target"))
        voxel_cache_for(state).ingest_find_blocks(seen, dimension=self.st["dimension"])
        return ex, state

    def stop(self):
        return self._reply("stop", {}, fallback=super().stop)


class BullseyeOpportunityTests(unittest.TestCase):
    @staticmethod
    def offered(state):
        menu, _ = collect_objective_candidates(state, focus_goals=("bullseye",))
        return {candidate.goal_id for candidate in menu}

    def test_preparation_accepts_known_redstone_without_claiming_a_runnable_kit(self):
        kit = {"bow": 1, "flint": 1, "feather": 1, "stick": 2, "wheat": 9, "iron_pickaxe": 1}
        _, state = TargetWorld(items=kit, target=None).session()
        memo = memo_for(state)
        self.assertFalse(bullseye_preparation_ready(state, state.snapshot(), memo))
        memo.record_seen("redstone_ore", "redstone_ore", (4, 64, 0))
        self.assertTrue(bullseye_preparation_ready(state, state.snapshot(), memo))
        self.assertFalse(bullseye_kit_ready(state, state.snapshot(), memo))
        self.assertIn("缺标靶", HitBullseye.blocked(state))

    def test_preparation_requires_confirmed_weapon_and_complete_arrow_and_hay_inputs(self):
        kit = {"bow": 1, "flint": 1, "feather": 1, "stick": 2, "wheat": 9, "redstone": 4}
        for change in (
            {"bow": 0, "string": 3, "stick": 4},
            {"bow": 0, "crossbow": 1, "firework_rocket": 1},
            {"flint": 0},
            {"feather": 0},
            {"stick": 0},
            {"wheat": 8},
        ):
            with self.subTest(change=change):
                _, state = TargetWorld(items={**kit, **change}, target=None).session()
                self.assertFalse(bullseye_preparation_ready(state, state.snapshot(), memo_for(state)))
        _, state = TargetWorld(items=kit, target=None).session()
        memo = memo_for(state)
        self.assertTrue(bullseye_kit_ready(state, state.snapshot(), memo))
        self.assertTrue(bullseye_preparation_ready(state, state.snapshot(), memo))
        goal = GOAL_MAP["bullseye"]
        self.assertEqual(self.offered(state), {"bullseye"})
        ranked, = rank_actionable_goals(state, (goal,))
        self.assertEqual(ranked.step_goal.id, "bullseye")
        self.assertEqual(effective_goal_cost(goal, {goal.id: {"episodes": 4, "hits": 0}}, state=state), 45.0)
        state.invalidate_inventory()
        self.assertFalse(bullseye_preparation_ready(state, state.snapshot(), memo))

    def test_ready_stock_opens_bullseye_without_shoot_arrow(self):
        ready = {"iron_pickaxe": 1, "bow": 1, "arrow": 1}
        for stock in (
            {**ready, "target": 1},
            {**ready, "redstone": 4, "hay_block": 1},
            {**ready, "redstone": 4, "wheat": 9},
            {"iron_pickaxe": 1, "target": 1, "string": 3, "stick": 4, "flint": 1, "feather": 1},
        ):
            with self.subTest(stock=stock):
                _, state = TargetWorld(items=stock, target=None).session()
                self.assertEqual(self.offered(state), {"bullseye"})
                steps = rank_actionable_goals(state, (GOAL_MAP["bullseye"], GOAL_MAP["shoot_arrow"]))
                step = next(step for step in steps if step.root_goal.id == "bullseye")
                self.assertEqual(step.step_goal.id, "bullseye")

    def test_no_available_supply_route_means_no_objective_or_cheap_target_estimate(self):
        goal = GOAL_MAP["bullseye"]
        ready = {"iron_pickaxe": 1, "bow": 1, "arrow": 1}
        _, prepared = TargetWorld(items={**ready, "target": 1}).session()
        for stock in (
            {**ready, "redstone": 3, "hay_block": 1},
            {**ready, "redstone": 4, "wheat": 8},
            {"iron_pickaxe": 1, "target": 1, "bow": 1},
            {"iron_pickaxe": 1, "target": 1, "bow": 1, "firework_rocket": 1},
            {"iron_pickaxe": 1, "target": 1, "string": 2, "stick": 3, "flint": 1, "feather": 1,
             "iron_ingot": 2, "oak_planks": 2},  # The hook and extra sticks need three planks together.
        ):
            with self.subTest(stock=stock):
                _, state = TargetWorld(items=stock, target=None).session()
                self.assertEqual(self.offered(state), set())
                self.assertEqual(rank_actionable_goals(state, (goal,)), [])
                self.assertGreater(effective_goal_cost(goal, state=state), effective_goal_cost(goal, state=prepared))

    def test_one_missing_stick_can_trigger_bounded_wood_prep(self):
        base = {"iron_pickaxe": 1, "target": 1, "string": 3}
        for stock in ({"arrow": 1, "stick": 2}, {"flint": 1, "feather": 1, "stick": 3}):
            with self.subTest(stock=stock):
                _, state = TargetWorld(items={**base, **stock}, target=None).session()
                self.assertEqual(self.offered(state), {"bullseye"})
                goal = GOAL_MAP["bullseye"]
                self.assertGreater(effective_goal_cost(goal, state=state), goal.est_cost_s)

    def test_bullseye_prepares_arrows_without_skeleton_while_target_needs_redstone(self):
        for wood in ({"stick": 2}, {"oak_planks": 2}):
            with self.subTest(wood=wood):
                kit = {"iron_pickaxe": 1, "bow": 1, "flint": 1, "feather": 1, "hay_block": 1}
                world = TargetWorld(items={**kit, **wood}, target=None)
                world.blocks[_TABLE] = "crafting_table"
                ex, state = world.session()
                memo_for(state).record_station("crafting_table", _TABLE)
                memo_for(state).record_seen("redstone_ore", "redstone_ore", (4, 64, 0))
                planner = RulePlanner(target_goal="bullseye")
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual((skill.name, skill.args.get("item")), ("craft_gear", "arrow"))

                def craft(world, item, count, **_):
                    for ingredient, need in RECIPES[item].ingredients:
                        name = "oak_planks" if ingredient == "#planks" else ingredient
                        world.items[name] -= count * need
                    gained = count * RECIPES[item].output
                    world.items[item] = world.items.get(item, 0) + gained
                    return {"crafted": item, "gained": gained}

                world.queue("craft", *([craft] if "oak_planks" in wood else []), craft)
                world.queue("find_blocks", _find(("crafting_table", _TABLE)))
                drive(skill, ex, state)
                self.assertEqual(state.count("arrow"), 4)
                world.assert_exhausted()
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual(skill.name, "gather_redstone")

    def test_confirmed_nearby_camp_stock_is_withdrawn_then_used(self):
        chest = (0, 64, 2)
        world = TargetWorld(items={"iron_pickaxe": 1, "bow": 1, "arrow": 1}, target=None)
        world.blocks[chest] = "chest"
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(state.pos, chest=(30, 64, 0), stored_items={"target": 1})
        self.assertEqual(self.offered(state), set())
        memo.set_camp(state.pos, chest=chest, stored_items={"target": 1}, chest_role="kit")
        self.assertEqual(self.offered(state), {"bullseye"})

        def view(world, *, target, **_):
            self.assertEqual(target, {"pos": list(chest)})
            items = [] if world.items.get("target") else [{"name": "target", "count": 1, "slot": 0}]
            return {"window": "chest", "sections": {"container": items}}

        def take(world, *, target, ops, **_):
            self.assertEqual(target, {"pos": list(chest)})
            self.assertEqual(ops, [{"op": "take", "from": "container", "item": "target", "count": 1}])
            world.items["target"] = 1
            return {"done": [{"op": "take", "from": "container", "took": {"target": 1}}]}

        world.queue("window_view", view, view)
        world.queue("window_act", take)
        world.queue("advancements", _progress(), _progress(), _progress(True))
        world.queue("find_blocks", _find())
        world.queue("shoot", _fire)
        drive(HitBullseye(), ex, state)
        self.assertEqual(world.blocks[(1, 64, 0)], "target")
        self.assertEqual(ex.acts.count("shoot"), 1)
        self.assertNotIn("target", memo.get_camp()["stored_items"])
        world.assert_exhausted()


class TargetTests(unittest.TestCase):
    def test_craft_gear_turns_nine_wheat_into_hay(self):
        skill = CraftGear(item="hay_block")
        world = TargetWorld(items={"wheat": 8}, target=None)
        world.blocks[_TABLE] = "crafting_table"
        ex, state = world.session()
        self.assertFalse(skill.can_start(state))
        world.items["wheat"] = 9
        state.set_inventory(world.inventory())
        self.assertTrue(skill.can_start(state))
        self.assertEqual(skill.material_plan(skill.args, state), (("wheat", 9, "consume"),))

        def craft(world, item, count, **_):
            self.assertEqual((item, count), ("hay_block", 1))
            world.items["wheat"] -= 9
            world.items[item] = 1
            return {"crafted": item}

        world.queue("find_blocks", _find(("crafting_table", _TABLE)))
        world.queue("craft", craft)
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual((state.count("wheat"), state.count("hay_block")), (0, 1))
        self.assertFalse(skill.can_start(state))
        world.assert_exhausted()

    def test_blocks_before_scanning_when_no_target_or_materials_are_known(self):
        world = TargetWorld(items={"bow": 1, "arrow": 1}, target=None)
        world.queue("advancements", _progress())
        ex, state = world.session()
        self.assertIn("缺标靶", HitBullseye.blocked(state))
        with self.assertRaisesRegex(Replan, "缺标靶") as caught:
            drive(HitBullseye(), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertNotIn("find_blocks", [method for method, _ in world.calls])
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()

    def test_only_nearby_same_dimension_cached_target_can_open_opportunity(self):
        world = TargetWorld(items={"iron_pickaxe": 1, "bow": 1, "arrow": 1}, target=None)
        _, state = world.session()
        cache = voxel_cache_for(state)
        cache.ingest_find_blocks(_find(("target", _TARGET)), dimension="the_nether")
        cache.ingest_find_blocks(_find(("target", (48, 64, 0))), dimension="overworld")
        self.assertIn("缺标靶", HitBullseye.blocked(state))

        cache.ingest_find_blocks(_find(("target", _TARGET)), dimension="overworld")
        self.assertEqual(HitBullseye.blocked(state), "")
        self.assertEqual(BullseyeOpportunityTests.offered(state), {"bullseye"})

    def test_uses_observed_block_face_center_and_requires_advancement(self):
        world = TargetWorld()
        world.queue("advancements", _progress(), _progress(), _progress(True))
        world.queue("find_blocks", _find(("target", _TARGET)))
        world.queue("shoot", _fire)
        ex, state = world.session()
        steps = drive(HitBullseye(), ex, state)
        actual, = [call for method, call in world.calls if method == "shoot"]
        self.assertEqual(actual["pos"], [32.01, 64.5, 0.5])
        self.assertEqual(actual["stop_on"], ("hurt", "death"))
        self.assertEqual(ex.acts, ["shoot"])
        self.assertEqual(steps[-2]["ammo_spent"], {"arrow": 1})
        self.assertGreaterEqual(steps[-2]["horizontal"], 30)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_crafts_target_walks_observed_corridor_and_fires_once(self):
        world = TargetWorld(items={"bow": 1, "arrow": 2, "redstone": 4, "hay_block": 1}, target=None)
        world.blocks[_TABLE] = "crafting_table"
        world.queue("advancements", _progress(), _progress(), _progress(True))
        world.queue("find_blocks", _find(), _find(("crafting_table", _TABLE)), _find())

        def craft(world, item, count, **kwargs):
            for ingredient, need in RECIPES[item].ingredients:
                world.items[ingredient] -= count * need
            world.items[item] = 1
            return {"crafted": item}

        world.queue("craft", craft)
        world.queue("shoot", _fire)
        ex, state = world.session()
        drive(HitBullseye(), ex, state)
        self.assertEqual(ex.acts[:2], ["craft", "place"])
        self.assertIn("move_to", ex.acts)
        self.assertEqual(ex.acts[-1], "shoot")
        self.assertEqual(ex.acts.count("shoot"), 1)
        self.assertEqual(world.blocks[(1, 64, 0)], "target")
        world.assert_exhausted()

    @patch("mcagent.skills.target.time.sleep")
    def test_crafts_missing_weapon_ammo_and_target_from_one_kit(self, _sleep):
        for weapon, stock, products in (
            ("bow", {"bow": 1, "stick": 2, "wheat": 9}, ("arrow", "hay_block", "target")),
            ("bow", {"string": 3, "crossbow": 1, "firework_rocket": 1, "oak_planks": 2, "wheat": 9},
             ("stick", "bow", "arrow", "hay_block", "target")),
            ("crossbow", {"string": 2, "iron_ingot": 2, "stick": 3, "oak_planks": 3, "hay_block": 1},
             ("stick", "tripwire_hook", "crossbow", "arrow", "target")),
        ):
            with self.subTest(weapon=weapon):
                world = TargetWorld(items={**stock, "flint": 1, "feather": 1, "redstone": 4, "iron_pickaxe": 1},
                                    target=None)
                world.blocks[_TABLE] = "crafting_table"
                world.queue("advancements", _progress(), _progress(), _progress(True))
                table_reads = sum(RECIPES[item].requires_table for item in products)
                world.queue("find_blocks", _find(), *[_find(("crafting_table", _TABLE))] * table_reads, _find())

                def craft(world, item, count, **_):
                    recipe = RECIPES[item]
                    for ingredient, need in recipe.ingredients:
                        name = "oak_planks" if ingredient == "#planks" else ingredient
                        self.assertGreaterEqual(world.items.get(name, 0), count * need)
                        world.items[name] -= count * need
                    world.items[item] = world.items.get(item, 0) + count * recipe.output
                    return {"crafted": item}

                world.queue("craft", *[craft] * len(products))
                world.queue("shoot", _fire)
                ex, state = world.session()
                self.assertEqual(BullseyeOpportunityTests.offered(state), {"bullseye"})
                steps = drive(HitBullseye(), ex, state)

                self.assertEqual(tuple(args["item"] for method, args in world.calls if method == "craft"), products)
                self.assertEqual(ex.acts[:len(products) + 1], ["craft"] * len(products) + ["place"])
                self.assertEqual(world.blocks[(1, 64, 0)], "target")
                actual, = [args for method, args in world.calls if method == "shoot"]
                self.assertEqual(actual["weapon"], weapon)
                self.assertEqual((state.count("arrow"), state.count("firework_rocket")), (3, stock.get("firework_rocket", 0)))
                self.assertTrue(steps[-1]["advancement_confirmed"])
                world.assert_exhausted()

    @patch("mcagent.skills.target.time.sleep")
    def test_places_target_and_shoots_from_five_block_slope_with_grass(self, sleep):
        world = TargetWorld(items={"target": 1, "bow": 1, "arrow": 1}, target=None)
        world.blocks = {
            (x, 63 + max(0, x) // 6, z): "stone"
            for x in range(-1, 35)
            for z in range(-2, 3)
        }
        world.blocks[(30, 69, 0)] = "short_grass"
        world.queue("find_blocks", _find())
        world.queue("advancements", _progress(), _progress(), _progress(True))
        world.queue("shoot", _fire)
        ex, state = world.session()
        steps = drive(HitBullseye(), ex, state)

        self.assertEqual(world.blocks[(-1, 64, 0)], "target")
        self.assertIn([30.5, 69, 0.5], [call["pos"] for method, call in world.calls if method == "move_to"])
        self.assertEqual(world.st["pos"], [31.5, 69.0, 0.5])
        self.assertGreaterEqual(steps[-2]["horizontal"], 31)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_crossbow_without_compatible_ammo_and_missing_weapon_replan(self):
        for items in ({"crossbow": 1, "firework_rocket": 1}, {"arrow": 1}):
            with self.subTest(items=items):
                world = TargetWorld(items=items)
                world.queue("advancements", _progress())
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "弓弩和箭矢"):
                    drive(HitBullseye(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_short_range_or_occlusion_sets_environment_blocked(self):
        for target, wall in (((29, 64, 0), False), (_TARGET, True)):
            with self.subTest(target=target, wall=wall):
                world = TargetWorld(target=target)
                world.blocks = {target: "target", (0, 63, 0): "stone", (1, 63, 0): "stone"}
                if wall:
                    world.blocks[(8, 65, 0)] = "stone"
                world.queue("advancements", _progress())
                world.queue("find_blocks", _find(("target", target)))
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(HitBullseye(), ex, state)
                self.assertEqual(caught.exception.missing_predicate, "safe_bullseye_lane")
                self.assertIn("半径 40 格", caught.exception.searched_volume)
                self.assertEqual(caught.exception.wake_on, "chunk_moved")
                self.assertEqual(ex.acts, [])

    @patch("mcagent.skills.target.time.sleep")
    def test_fired_success_and_predicted_hit_cannot_replace_achievement(self, sleep):
        world = TargetWorld(items={"bow": 1, "arrow": 5})
        world.queue("advancements", *[_progress()] * 6)
        world.queue("find_blocks", _find(("target", _TARGET)))
        world.queue("shoot", *[_fire] * 4)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "进度.*未确认"):
            drive(HitBullseye(), ex, state)
        self.assertEqual(ex.acts, ["shoot"] * 4)
        sleep.assert_called()
        world.assert_exhausted()

    @patch("mcagent.skills.target.time.sleep")
    def test_walks_one_block_slope_and_corrects_miss_with_mixed_arrows(self, sleep):
        target = (0, 64, 0)
        world = TargetWorld(items={"bow": 1, "arrow": 1, "spectral_arrow": 1}, target=target)
        world.st["pos"] = [1.5, 64.0, 0.5]
        for x in range(16, 35):
            for z in range(-2, 3):
                world.blocks[(x, 64, z)] = "stone"
        world.queue("find_blocks", _find(("target", target)))
        world.queue("advancements", _progress(), _progress(), _progress(), _progress(True))

        def miss(world, **kwargs):
            world.items["spectral_arrow"] -= 1
            return {"fired": True}

        world.queue("shoot", miss, _fire)
        ex, state = world.session()
        steps = drive(HitBullseye(), ex, state)
        first, second = (call for method, call in world.calls if method == "shoot")
        self.assertEqual(first["pos"], [0.99, 64.5, 0.5])
        self.assertEqual(second["pos"], [0.99, 64.35, 0.5])
        self.assertEqual(world.st["pos"], [32.5, 65.0, 0.5])
        self.assertEqual(world.items["spectral_arrow"], 0)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_waits_for_delayed_ammo_debit_before_retrying(self):
        world = TargetWorld()
        world.queue("find_blocks", _find(("target", _TARGET)))
        world.queue("advancements", _progress(), _progress(), _progress(), _progress(True))
        world.queue("shoot", {"fired": True}, _fire)
        ex, state = world.session()

        def settle_ammo(_delay):
            if world.items["arrow"] == 2:
                world.items["arrow"] -= 1

        with patch("mcagent.skills.target.time.sleep", side_effect=settle_ammo):
            steps = drive(HitBullseye(), ex, state)

        self.assertEqual(ex.acts, ["shoot", "shoot"])
        self.assertEqual(world.items["arrow"], 0)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_no_follow_up_when_nearby_hostile_arrives(self):
        world = TargetWorld()
        world.queue("find_blocks", _find(("target", _TARGET)))
        world.queue("advancements", _progress(), _progress(), _progress())

        def during_flight(_delay):
            world.st["nearest_hostile"] = {"id": 10, "name": "zombie", "dist": 10}

        world.queue("shoot", _fire)
        ex, state = world.session()
        with patch("mcagent.skills.target.time.sleep", side_effect=during_flight):
            with self.assertRaisesRegex(Replan, "近敌"):
                drive(HitBullseye(), ex, state)
        self.assertEqual(ex.acts, ["shoot"])
        world.assert_exhausted()

    def test_multiple_arrow_debit_stops_before_claiming_progress(self):
        world = TargetWorld()
        world.queue("advancements", _progress(), _progress())
        world.queue("find_blocks", _find(("target", _TARGET)))

        def double_debit(world, **kwargs):
            world.items["arrow"] -= 2
            return {"fired": True}

        world.queue("shoot", double_debit)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "单箭物资不一致"):
            drive(HitBullseye(), ex, state)
        self.assertEqual(ex.acts, ["shoot"])
        world.assert_exhausted()

    def test_already_recorded_goal_never_shoots_again(self):
        world = TargetWorld(items={})
        world.queue("advancements", _progress(True))
        ex, state = world.session()
        self.assertEqual(drive(HitBullseye(), ex, state), [])
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()

    def test_abort_after_shoot_stops_observed_lingering_draw(self):
        world = TargetWorld()
        world.queue("advancements", _progress(), _progress())
        world.queue("find_blocks", _find(("target", _TARGET)))

        def left_drawing(world, **kwargs):
            world.st["using_item"] = {"name": "bow", "elapsed_ms": 1}
            return {"fired": True}

        def stop(world):
            world.st["using_item"] = None
            return {}

        world.queue("shoot", left_drawing)
        world.queue("stop", stop)
        ex, state = world.session()
        skill = HitBullseye()
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertEqual(ex.acts, ["shoot"])
        self.assertIsNone(world.st["using_item"])
        self.assertEqual([method for method, _ in world.calls if method == "stop"], ["stop"])
        world.assert_exhausted()

    def test_material_plan_counts_arrow_and_nine_wheat_only_on_craft_path(self):
        world = TargetWorld(items={"crossbow": 1, "arrow": 2, "wheat": 9, "redstone": 4})
        _, state = world.session()
        self.assertEqual(set(HitBullseye.material_plan({}, state)), {
            ("crossbow", 1, "borrow"), ("arrow", 1, "consume"),
            ("wheat", 9, "consume"), ("redstone", 4, "consume"),
        })

    @patch("mcagent.skills.target._ENABLE_TRAPDOOR_DROP", True)
    def test_falling_arrow_flag_has_no_side_effects(self):
        world = TargetWorld()
        world.queue("advancements", _progress())
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "落箭路线待实测"):
            drive(HitBullseye(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_not_ready_or_jumping_replans_without_false_env_blocked(self):
        world = TargetWorld()
        world.st["ready"] = False
        world.queue("advancements", _progress())
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "not_ready"):
            drive(HitBullseye(), ex, state)
        world.assert_exhausted()

        jumping = TargetWorld()
        jumping.st["jumping"] = True
        jumping.queue("advancements", _progress())
        ex2, state2 = jumping.session()
        with self.assertRaisesRegex(Replan, "落脚"):
            drive(HitBullseye(), ex2, state2)
        jumping.assert_exhausted()
