"""P5 tests with explicit inventories, block snapshots and dimension-change receipts."""
from __future__ import annotations

import unittest
from math import dist, floor
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.goals import GOAL_MAP, diagnose_goal_gap, rank_actionable_goals
from mcagent.loop.policy import RulePlanner
from mcagent.planner.skill_choice import menu, validate_choice
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import REGISTRY, nether_mining
from mcagent.skills.camp_access import observe_camp_deposit_access
from mcagent.skills.diamond import CraftDiamondGear, MineDiamond
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, LandmarkTravelPaused, goto_known_landmark_or_biome
from mcagent.skills.nether import BuildAndEnterPortal, GatherFlint, MineObsidian
from mcagent.skills.nether_cast import _collect_lava, _cool, _guard, _lava_routes, _source_routes, cast_supplied
from mcagent.skills.nether_cast_access import approach_lava_pool
from mcagent.skills.nether_mining import _cast_site, _require_cast_water, _work_standing, try_cast_mine_obsidian
from mcagent.skills.surface_departure import _local_blocked
from mcagent.skills.nether_portal import Frame, _cast_portal_frame_from_lava, nether_preflight_ready
from mcagent.skills.nether_site import _cell, _stable, _standing
from mcagent.skills.ruined_portal import ruined_portal_site, visit_ruined_portal
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.structure_loot import LootStructure, RUINED_PORTAL_CHEST_LOOTED, RUINED_PORTAL_LOOTED
from mcagent.skills.water_source import (
    WATER_CAST_DROP, cast_water_floor, cast_water_ledger, remembered_water, scan_surface_water,
)
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.world_memo import memo_for, nearest_water_source
from test_terrain_view import _Gateway

_PICK = "diamond_pickaxe"
_FRAME = Frame((-1, 64, 1), "x")
_ACTIVE = Frame((-1, 63, 1), "x")


class NetherWorld(ScriptedWorld):
    def __init__(self, *, items=None, extra=None, observed=()):
        ground = {(x, 63, z): "stone" for x in range(-4, 9) for z in range(-4, 9)}
        ground.update(extra or {})
        super().__init__(blocks=ground, items=items or {})
        self.st["dimension"] = "overworld"
        self.observed = tuple(observed)
        self.held = None
        self.unloaded = set()
        self.properties = {}
        self.silk_touch = set()

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        self.calls.append(("find_blocks", {"types": types, "radius": radius}))
        return {"blocks": [{"name": self.blocks[pos], "pos": list(pos),
                            "properties": self.properties.get(pos, {})} for pos in self.observed
                           if self.blocks.get(pos) in types
                           and dist(self.st["pos"], [v + 0.5 for v in pos]) <= radius
                           and all(str(self.properties.get(pos, {}).get(key)) == str(value)
                               for key, value in (properties or {}).items())][:limit]}

    def get_block(self, pos):
        pos = tuple(pos)
        if "nether" in self.st["dimension"]:
            self.calls.append(("destination_block", {"pos": pos}))
        if pos in self.unloaded:
            raise ApiError("not_loaded", "fixture unloaded")
        result = super().get_block(pos)
        return {**result, "properties": self.properties.get(pos, {})}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for slot in inv["items"]:
            if slot["name"] in (_PICK, "netherite_pickaxe"):
                slot["durability"] = [15, 100]
            if slot["name"] in self.silk_touch:
                slot["enchantments"] = [{"name": "minecraft:silk_touch", "level": 1}]
        inv["held"] = next((it for it in inv["items"] if it["name"] == self.held), None)
        inv["empty_slots"] = max(0, 36 - len(inv["items"]))
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is None:
            return super().dig(pos, collect=collect, stop_on=stop_on)
        return self._reply("dig", dict(pos=pos, collect=collect, tool=tool, stop_on=stop_on))


def _departure_supplies(armor="iron_chestplate", **items):
    return {"obsidian": 10, armor: 1, "shield": 1, "flint_and_steel": 1,
            "cooked_beef": 8, "cobblestone": 32, **items}


def _equip(world, *, item, slot, **kwargs):
    world.held = item
    return {"held": world.inventory()["held"]}


def _dig(world, *, pos, collect, **kwargs):
    return GridWorld.dig(world, pos, collect=collect, **kwargs)


def _move(world, **kwargs):
    return GridWorld.move_to(world, **kwargs)


def _place(world, *, item, pos, **kwargs):
    x, y, z = pos
    adjacent = ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z),
                (x, y, z + 1), (x, y, z - 1))
    if not any(world.blocks.get(p) in {"stone", "obsidian", "cobblestone", "dirt"} for p in adjacent):
        raise AssertionError(f"fixture 未安排 {pos} 的放置贴面")
    return GridWorld.place(world, item, pos, **kwargs)


def _gateway_pour_target(world, pos):
    """Official session.js useBucket: air over a full block or the eye-selected face."""
    x, y, z = pos
    if world.get_block(pos)["name"] in {"air", "lava"} and world.blocks.get((x, y - 1, z)) in {
        "stone", "deepslate", "obsidian", "cobblestone", "dirt",
    }:
        return pos
    px, py, pz = world.st["pos"]
    dx, dy, dz = px - (x + 0.5), py + 1.62 - (y + 0.5), pz - (z + 0.5)
    ax, ay, az = abs(dx), abs(dy), abs(dz)
    if dy > 0.5:
        return x, y + 1, z
    if ax >= ay and ax >= az:
        return x + (dx > 0) - (dx < 0), y, z
    if az >= ay:
        return x, y, z + (dz > 0) - (dz < 0)
    return x, y + (dy > 0) - (dy < 0), z


def _activate(frame, *, igniter="flint_and_steel"):
    def respond(world, *, pos, item, **kwargs):
        if item != igniter or tuple(pos) not in frame.ring[:2]:
            raise AssertionError("fixture 点火目标不在已观察的底框")
        if not all(world.blocks.get(p) == "obsidian" for p in frame.ring):
            raise AssertionError("fixture 点火前框不完整")
        world._need(item)
        if item == "fire_charge":
            world.items[item] -= 1
        for cell in frame.inside:
            world.blocks[cell] = "nether_portal"
        return {"changed": True}
    return respond


def _gravel_drop(item, *, expected_pos=None):
    def respond(world, *, pos, tool, **kwargs):
        if expected_pos is not None and tuple(pos) != expected_pos:
            raise AssertionError(f"挖到了 {pos}，预期 {expected_pos}")
        if tool != "hand" or world.held in world.silk_touch:
            raise AssertionError("没有锁定无精准采集的主手")
        if world.blocks.pop(tuple(pos)) != "gravel":
            raise AssertionError("没有挖到砾石")
        if item:
            world.items[item] = world.items.get(item, 0) + 1
        return {"dug": "gravel"}
    return respond


def _craft_igniter(world, *, item, count, **kwargs):
    if (item, count) != ("flint_and_steel", 1):
        raise AssertionError("合成了错误的铁器")
    for material in ("flint", "iron_ingot"):
        if world.items.get(material, 0) < 1:
            raise AssertionError(f"合成前缺少 {material}")
        world.items[material] -= 1
    world.items[item] = 1
    return {"crafted": item, "gained": 1}


def _arrive(*, narrow=False, on_fire=False):
    def respond(world, *, pos, **kwargs):
        world.st.update(dimension="minecraft:the_nether", pos=[80.5, 50, -30.5],
                        on_fire=on_fire, sneaking=False)
        world.blocks = {(80, 49, -31): "obsidian", (80, 50, -31): "nether_portal",
                        (80, 51, -31): "nether_portal"}
        if not narrow:
            world.blocks[81, 49, -31] = "netherrack"
        return {"dimension_changed": {"from": "overworld", "to": "the_nether"}, "pos": world.st["pos"]}
    return respond


def _active_world():
    world = NetherWorld(extra={
        **{pos: "obsidian" for pos in _ACTIVE.ring},
        **{pos: "nether_portal" for pos in _ACTIVE.inside},
    }, observed=_ACTIVE.inside)
    world.properties.update({pos: {"axis": "x"} for pos in _ACTIVE.inside})
    return world


def _script_first_touch_return(world, *, after_stop=True):
    """Return after a few ready status reads with the bot still in the destination portal."""
    armed = not after_stop
    reads = 0
    original_stop = world.stop

    def stop(*args, **kwargs):
        nonlocal armed
        armed = True
        return original_stop(*args, **kwargs)

    def status(timeout=10):
        nonlocal reads
        if (armed and world.st["dimension"] == "minecraft:the_nether"
                and world.blocks.get(_cell(world.st["pos"])) == "nether_portal"):
            reads += 1
            if reads >= 6:  # Include the in-place C-1566 survey before the return polls.
                world.st.update(dimension="overworld", pos=[0.5, 64.0, 0.5],
                                in_lava=False, on_fire=False, nearest_hostile=None)
        return GridWorld.status(world)

    if after_stop:
        world.stop = stop
    world.status = status


class NetherContractTests(unittest.TestCase):
    def test_registers_only_offline_l3_and_blocks_unknown_world(self):
        self.assertIs(REGISTRY["mine_obsidian"], MineObsidian)
        self.assertIs(REGISTRY["build_and_enter_portal"], BuildAndEnterPortal)
        self.assertNotIn("build_pattern", REGISTRY)
        self.assertEqual({MineObsidian.verified, BuildAndEnterPortal.verified}, {"live"})
        self.assertTrue(MineObsidian.blocked(State()))
        self.assertTrue(BuildAndEnterPortal.blocked(State()))

    def test_early_inventory_blocks_late_skills_in_the_model_fallback(self):
        choices = {
            MineDiamond: {},
            CraftDiamondGear: {"item": "diamond_pickaxe"},
            MineObsidian: {},
            BuildAndEnterPortal: {},
        }
        for items in ({}, {"stone_pickaxe": 1}):
            _, state = NetherWorld(items=items).session()
            ready, _, held = menu(state, include_held=True).partition("暂不可启动（原因）：")
            for skill, args in choices.items():
                with self.subTest(items=items, skill=skill.name):
                    self.assertTrue(skill.blocked(state))
                    self.assertNotIn(f"- {skill.name}(", ready)
                    self.assertIn(f"- {skill.name}：", held)
                    ok, _ = validate_choice({"skill": skill.name, "args": args}, state)
                    self.assertFalse(ok)

    def test_obsidian_gate_accepts_owned_obsidian_or_diamond_tier_pick(self):
        for items in ({"obsidian": 1}, {_PICK: 1}, {"netherite_pickaxe": 1}):
            with self.subTest(items=items):
                _, state = NetherWorld(items=items).session()
                self.assertEqual(MineObsidian.blocked(state), "")

    def test_portal_gate_needs_full_stock_or_witnessed_overworld_portal(self):
        _, state = NetherWorld(items={"obsidian": 9, "flint_and_steel": 1}).session()
        memo = memo_for(state)
        memo.record_active_portal(_ACTIVE.inside[0], dimension="the_nether")
        self.assertIn("黑曜石", BuildAndEnterPortal.blocked(state))
        memo.record_active_portal(_ACTIVE.inside[0], dimension="overworld")
        self.assertEqual(BuildAndEnterPortal.blocked(state), "")

        _, stocked = NetherWorld(items={"obsidian": 10}).session()
        self.assertEqual(BuildAndEnterPortal.blocked(stocked), "")
        _, buckets_only = NetherWorld(items={"water_bucket": 1, "lava_bucket": 1}).session()
        self.assertTrue(BuildAndEnterPortal.blocked(buckets_only))
        world = NetherWorld()
        world.st["dimension"] = "minecraft:the_nether"
        _, landed = world.session()
        self.assertEqual(BuildAndEnterPortal.blocked(landed), "")

    def test_portal_lava_evidence_bypasses_obsidian_chain(self):
        _, state = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1}).session()
        goal = GOAL_MAP["enter_the_nether"]
        self.assertIn("form_obsidian", diagnose_goal_gap(goal, state)["missing_prereqs"])
        memo_for(state).record_landmark("lava_source", (3, 63, 1))
        self.assertEqual(BuildAndEnterPortal.blocked(state), "")
        self.assertEqual(diagnose_goal_gap(goal, state)["missing_prereqs"], [])
        self.assertFalse(state.count(_PICK))
        self.assertFalse(state.count("obsidian"))

    def test_cooled_cast_anchor_is_not_cast_evidence(self):
        world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1})
        world.st["is_day"] = True
        _, state = world.session()
        memo = memo_for(state)
        anchor = (3, 63, 1)
        memo.record_landmark("lava_source", anchor)
        self.assertTrue(cast_supplied(state))
        self.assertEqual(BuildAndEnterPortal.blocked(state), "")

        memo.cool_cast_anchor(anchor, reason="fixture")
        self.assertFalse(cast_supplied(state))
        self.assertNotEqual(BuildAndEnterPortal.blocked(state), "")
        gap = diagnose_goal_gap(GOAL_MAP["enter_the_nether"], state)
        self.assertIn("form_obsidian", gap["missing_prereqs"])
        self.assertIn("prep_diamond_pickaxe", gap["missing_prereqs"])

    def test_exhausted_source_recheck_cools_the_anchor(self):
        world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1}, extra={(3, 63, 1): "lava"})
        world.properties[(3, 63, 1)] = {"level": "3"}  # flowing lava is not a bucket source
        world.st.update(pos=[0.5, 64.0, 0.5], is_day=True)
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (3, 63, 1)
        memo.record_landmark("lava_source", anchor)
        self.assertTrue(cast_supplied(state))

        self.assertEqual(list(_lava_routes(ex, state, (0, 64, 0), 1, set(), require_all=False)), [])
        self.assertTrue(memo.cast_anchor_cooling(anchor))
        self.assertFalse(cast_supplied(state))

    def test_obsidian_stock_supply_needs_a_diamond_tier_pick(self):
        # Holding 1 looted obsidian used to keep the ten-block supply goal alive and re-dispatch
        # mine_obsidian every tick even though no pick could produce the rest.
        world = NetherWorld(items={"obsidian": 1, "water_bucket": 1, "flint_and_steel": 1, "bucket": 2})
        world.st["is_day"] = True
        _, state = world.session()
        goal = GOAL_MAP["enter_the_nether"].for_state(state)
        self.assertNotIn("mine_obsidian", [fallback for _, fallback, _ in goal.gather_fallbacks])
        self.assertNotIn("obsidian>=10", goal.prereq_items)

        world.items[_PICK] = 1
        state.set_inventory(world.inventory())
        picked = GOAL_MAP["enter_the_nether"].for_state(state)
        self.assertIn("mine_obsidian", [fallback for _, fallback, _ in picked.gather_fallbacks])
        self.assertIn("obsidian>=10", picked.prereq_items)

    def test_focused_portal_prepares_casting_bucket_before_mining_diamonds(self):
        world = NetherWorld(items=_departure_supplies(
            obsidian=0, flint_and_steel=0, flint=1, iron_ingot=2, iron_pickaxe=1, furnace=1,
        ))
        world.st["is_day"] = True
        _, state = world.session()
        planner = RulePlanner().for_objective("enter_the_nether")
        planner.completed_advancements.update({"minecraft:story/smelt_iron", "minecraft:story/iron_tools"})
        # Without a same-world lava lead the existing diamond/obsidian chain stays in place.
        memo = memo_for(state)
        memo.record_landmark("lava_source", (12, 63, 0), dimension="the_nether")
        self.assertIn("form_obsidian", diagnose_goal_gap(GOAL_MAP["enter_the_nether"], state)["missing_prereqs"])
        memo.record_landmark("lava_source", (12, 63, 0), dimension="overworld")

        smelt, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(smelt, reason)
        self.assertEqual((smelt.name, smelt.args["count"]), ("smelt_iron", 2))

        world.items["iron_ingot"] = 4
        state.set_inventory(world.inventory())
        bucket, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(bucket, reason)
        self.assertEqual((bucket.name, bucket.args["item"]), ("craft_iron_gear", "bucket"))

        world.items.update(iron_ingot=1, bucket=1)
        state.set_inventory(world.inventory())
        fill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(fill, MineObsidian, reason)
        self.assertTrue(fill.args["fill_bucket"])

        world.items.update(bucket=0, water_bucket=1)
        state.set_inventory(world.inventory())
        igniter, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(igniter, reason)
        self.assertEqual((igniter.name, igniter.args["item"]), ("craft_iron_gear", "flint_and_steel"))

        world.items.update(iron_ingot=0, flint=0, flint_and_steel=1)
        state.set_inventory(world.inventory())
        build, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(build, BuildAndEnterPortal, reason)
        self.assertTrue(build.args["first_touch"])
        self.assertFalse(build.args["strict_preflight"])

    def test_focused_portal_prepares_ignition_before_mining_a_frame_for_a_known_pool(self):
        # ep-001075 started with both filled buckets and a diamond pick, but no ignition.
        world = NetherWorld(items={_PICK: 1, "iron_pickaxe": 1, "water_bucket": 1, "lava_bucket": 1,
                                   "cobblestone": 64, "furnace": 1, "coal": 17, "diamond": 1})
        world.st.update(is_day=True, health=12.48, food=13)
        _, state = world.session()
        memo = memo_for(state)
        anchor = (12, 63, 0)
        memo.record_landmark("surface_lava", anchor)
        planner = RulePlanner().for_objective("enter_the_nether")
        planner.completed_advancements.update({"minecraft:story/smelt_iron", "minecraft:story/lava_bucket",
                                                "minecraft:story/mine_diamond"})

        supply, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(supply, reason)
        self.assertEqual((supply.name, supply.args["count"]), ("smelt_iron", 1))

        world.items["iron_ingot"] = 1
        state.set_inventory(world.inventory())
        supply, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(supply, GatherFlint, reason)

        world.items.update(iron_ingot=0, flint_and_steel=1)
        state.set_inventory(world.inventory())
        build, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(build, BuildAndEnterPortal, reason)
        self.assertTrue(build.args["first_touch"])
        self.assertFalse(build.args["build_only"])

    def test_focused_portal_does_not_mine_obsidian_while_ignition_iron_waits_for_day(self):
        world = NetherWorld(items={_PICK: 1, "iron_pickaxe": 1, "water_bucket": 1, "lava_bucket": 1,
                                   "cobblestone": 64, "furnace": 1, "coal": 17})
        world.st.update(is_day=False, health=12.48, food=13)
        _, state = world.session()
        memo_for(state).record_landmark("surface_lava", (12, 63, 0))
        planner = RulePlanner(target_goal="enter_the_nether")

        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNone(skill, reason)

        decision = planner.choose_for_objective(state)
        if decision.skill is None:
            self.assertEqual(decision.idle_wake_on, "day", decision.reason)
            self.assertTrue(decision.objective_deferred, decision.reason)
        else:
            self.assertEqual(decision.skill.name, "night_shelter", decision.reason)

        world.st["is_day"] = True
        state.set_status(world.status())
        supply, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(supply, reason)
        self.assertEqual((supply.name, supply.args["count"]), ("smelt_iron", 1))

    def test_focused_portal_keeps_obsidian_route_when_ignition_has_no_usable_pool(self):
        world = NetherWorld(items={_PICK: 1, "water_bucket": 1, "lava_bucket": 1})
        world.st["is_day"] = True
        _, state = world.session()
        memo = memo_for(state)
        anchor = (12, 63, 0)
        memo.record_landmark("surface_lava", anchor)
        memo.cool_cast_anchor(anchor, reason="unreachable")
        memo.record_landmark("lava_source", (3, 63, 2), dimension="the_nether")

        skill, reason = RulePlanner().for_objective("enter_the_nether").expand_objective_skill(state)
        self.assertIsInstance(skill, MineObsidian, reason)
        self.assertFalse(skill.args["fill_bucket"])
        self.assertEqual(skill.args["count"], 10)

    def test_focused_portal_fills_empty_bucket_at_surface_before_casting(self):
        world = NetherWorld(items=_departure_supplies(obsidian=0, bucket=1))
        world.st["is_day"] = True
        _, state = world.session()
        memo_for(state).record_landmark("lava_source", (12, 63, 0))
        planner = RulePlanner().for_objective("enter_the_nether")

        fill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(fill, MineObsidian, reason)
        self.assertTrue(fill.args["fill_bucket"])

        world.items.update(bucket=0, water_bucket=1)
        state.set_inventory(world.inventory())
        build, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(build, BuildAndEnterPortal, reason)

    def test_focused_portal_only_adds_water_prep_underground_with_same_world_water_hint(self):
        world = NetherWorld(items=_departure_supplies(obsidian=9, lava_bucket=9, bucket=1))
        world.st.update(is_day=True, pos=[0.5, 40, 0.5])
        _, state = world.session()
        remember_underground(state)
        memo = memo_for(state)
        memo.record_landmark("lava_source", (12, 40, 0))
        memo.record_landmark("water_source", (8, 40, 0), dimension="the_nether")
        planner = RulePlanner().for_objective("enter_the_nether")

        build, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(build, BuildAndEnterPortal, reason)

        memo.record_landmark("water_source", (8, 40, 0), dimension="overworld")
        fill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(fill, MineObsidian, reason)
        self.assertTrue(fill.args["fill_bucket"])

    def test_focused_portal_skips_water_prep_with_complete_stock_or_active_portal(self):
        for supplies, active in (({"obsidian": 10}, False), ({"lava_bucket": 10}, False), ({}, True)):
            with self.subTest(supplies=supplies, active=active):
                world = NetherWorld(items={**_departure_supplies(obsidian=0, bucket=1), **supplies})
                world.st["is_day"] = True
                _, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("lava_source", (12, 63, 0))
                if active:
                    memo.record_active_portal(_ACTIVE.inside[0], dimension="overworld")
                planner = RulePlanner().for_objective("enter_the_nether")

                build, reason = planner.expand_objective_skill(state)
                self.assertIsInstance(build, BuildAndEnterPortal, reason)

    def test_supplied_cast_ranks_before_more_diamonds_after_first_diamond(self):
        _, state = NetherWorld(items=_departure_supplies(
            obsidian=0, water_bucket=1, iron_pickaxe=1, diamond=1,
        )).session()
        memo_for(state).record_landmark("lava_source", (3, 63, 1))
        goals = tuple(GOAL_MAP[g] for g in ("mine_diamond", "enter_the_nether", "form_obsidian",
                                             "prep_diamond_pickaxe"))
        ranked = rank_actionable_goals(state, goals, completed_advs={"minecraft:story/smelt_iron"})
        self.assertEqual(ranked[0].step_goal.id, "enter_the_nether")

    def test_materials_are_observed_route_candidates(self):
        world = NetherWorld(items={_PICK: 1, "water_bucket": 1, "obsidian": 4,
                                   "cobblestone": 1, "flint_and_steel": 1})
        _, state = world.session()
        self.assertEqual(MineObsidian.material_plan({"count": 4}, state), ())
        self.assertEqual(MineObsidian.material_plan({"count": 5}, state),
                         ((_PICK, 1, "borrow"), ("water_bucket", 1, "borrow")))
        self.assertEqual(BuildAndEnterPortal.material_plan({}, state),
                         (("obsidian", 4, "consume"), ("cobblestone", 1, "borrow"),
                          ("flint_and_steel", 1, "borrow")))


class ObsidianTests(unittest.TestCase):
    def run_skill(self, world, *, count=1):
        ex, state = world.session()
        return drive(MineObsidian(count=count), ex, state), ex, state

    def test_holds_enough_skips_observations_and_actions(self):
        world = NetherWorld(items={"obsidian": 2})
        steps, ex, _ = self.run_skill(world, count=2)
        self.assertEqual(steps, [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.calls, [])

    def test_obsidian_stock_without_diamond_pick_blocks_before_any_dig(self):
        # A single looted obsidian used to pass the class gate, then the stock fallback raised a
        # plain Replan at the first nearby scan and was reselected on the next tick.
        world = NetherWorld(items={"obsidian": 1, "water_bucket": 1, "flint_and_steel": 1, "bucket": 2})
        world.st["is_day"] = True
        ex, state = world.session()
        memo_for(state).record_landmark("lava_source", (3, 63, 1))
        self.assertEqual(MineObsidian.blocked(state), "")
        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(count=10), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "diamond_pickaxe")
        self.assertEqual(caught.exception.wake_on, "inventory_changed")
        self.assertNotIn("dig", ex.acts)
        self.assertTrue(memo_for(state).cast_anchor_cooling((3, 63, 1)))
        self.assertFalse(cast_supplied(state))
        gap = diagnose_goal_gap(GOAL_MAP["enter_the_nether"], state)
        self.assertIn("prep_diamond_pickaxe", gap["missing_prereqs"])

    def test_work_standing_clearance_and_natural_support(self):
        feet, floor, head = (0, 64, 0), (0, 63, 0), (0, 65, 0)
        cases = (
            ("short_grass", "grass_block", "air", {}, {}, True),
            ("tall_grass", "mud", "tall_grass", {}, {}, True),
            ("snow", "snow_block", "air", {"layers": "2"}, {}, True),
            ("leaf_litter", "moss_block", "air", {}, {}, True),
            ("vine", "jungle_leaves", "air", {}, {"waterlogged": False}, True),
            ("fern", "oak_log", "air", {}, {}, True),
            ("air", "clay", "air", {}, {}, True),
            ("snow", "stone", "air", {"layers": "8"}, {}, False),
            ("glow_lichen", "stone", "air", {"waterlogged": True}, {}, False),
            ("air", "jungle_leaves", "air", {}, {"waterlogged": "true"}, False),
            ("short_grass", "stone", "oak_log", {}, {}, False),
            ("water", "stone", "air", {}, {}, False),
            ("fire", "stone", "air", {}, {}, False),
            ("air", "lava", "air", {}, {}, False),
            ("air", "powder_snow", "air", {}, {}, False),
        )
        for cover, support, ceiling, cover_props, floor_props, safe in cases:
            with self.subTest(cover=cover, support=support, ceiling=ceiling,
                              cover_props=cover_props, floor_props=floor_props):
                world = NetherWorld(extra={feet: cover, floor: support, head: ceiling})
                world.properties.update({feet: cover_props, floor: floor_props})
                ex, state = world.session()
                self.assertIs(_work_standing(ex, state.st), safe)

                gateway = _Gateway()
                gateway.blocks = world.blocks
                gateway.block_at = world.get_block
                gateway.motion["on_ground"] = True
                client = Client(Config("http://example.invalid", "", "", block_cache_ttl_s=15))
                self.addCleanup(client.session.close)
                client._call = gateway
                self.assertIs(_work_standing(Executor(client, State()), client.status()), safe)

    def test_steps_to_observed_dry_neighbor_before_looking_for_obsidian(self):
        ore = (3, 64, 0)
        world = NetherWorld(items={_PICK: 1}, observed=(ore,), extra={
            (0, 63, 0): "oak_slab",
            (1, 63, 0): "mud",
            (1, 64, 0): "short_grass",
            ore: "obsidian",
        })

        def move(world, *, pos, rng, **_):
            self.assertNotIn("find_blocks", [op for op, _ in world.calls])
            self.assertEqual((pos, rng), ([1.5, 64, 0.5], 0))
            world.st["pos"] = pos
            return {"pos": pos}

        world.queue("move_to", move)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        steps, _, state = self.run_skill(world)
        self.assertEqual([step["op"] for step in steps], ["move_to", "equip", "dig"])
        self.assertEqual(state.count("obsidian"), 1)

    def test_start_without_safe_neighbor_waits_for_chunk_move(self):
        world = NetherWorld(items={_PICK: 1}, extra={
            (0, 63, 0): "oak_slab",
            (1, 63, 0): "lava",
            (-1, 63, 0): "powder_snow",
            (0, 64, 1): "fire",
            (0, 63, -1): "jungle_leaves",
        })
        world.properties[0, 63, -1] = {"waterlogged": True}
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(), ex, state)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(caught.exception.missing_predicate, "safe_obsidian_stance")
        self.assertEqual(ex.acts, [])
        self.assertNotIn("find_blocks", [op for op, _ in world.calls])

    def test_failed_or_unconfirmed_neighbor_step_waits_for_chunk_move(self):
        for receipt in (ApiError("path_not_found", "fixture"), {"pos": [1.5, 64, 0.5]}):
            with self.subTest(receipt=receipt):
                world = NetherWorld(items={_PICK: 1}, extra={(0, 63, 0): "oak_slab"})
                world.queue("move_to", receipt)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(MineObsidian(), ex, state)
                self.assertEqual(caught.exception.wake_on, "chunk_moved")
                self.assertEqual(ex.acts, ["move_to"])
                self.assertNotIn("find_blocks", [op for op, _ in world.calls])

    def test_takes_only_shortfall_from_observed_chest_without_pick(self):
        box = (1, 64, 1)
        world = NetherWorld(items={"obsidian": 1}, extra={box: "chest"}, observed=(box,))

        def take(world, *, target, ops, **kwargs):
            self.assertEqual(target, {"pos": list(box)})
            self.assertEqual(ops, [{"op": "take", "from": "container", "item": "obsidian", "count": 1}])
            world.items["obsidian"] += 1
            return {"done": 1}

        world.queue("window_view",
                    {"window": "chest", "sections": {"container": [{"name": "obsidian", "count": 1}]}},
                    {"window": "chest", "sections": {"container": []}})
        world.queue("window_act", take)
        steps, _, state = self.run_skill(world, count=2)
        self.assertEqual([step["op"] for step in steps], ["window_view", "window_act", "window_view"])
        self.assertEqual(state.count("obsidian"), 2)
        world.assert_exhausted()

    def test_false_container_success_does_not_confirm_loot(self):
        box = (1, 64, 1)
        world = NetherWorld(extra={box: "chest"}, observed=(box,))
        world.queue("window_view",
                    {"window": "chest", "sections": {"container": [{"name": "obsidian", "count": 1}]}})
        world.queue("window_act", {"done": 1})
        with self.assertRaisesRegex(Replan, "背包未确认收到"):
            self.run_skill(world)
        world.assert_exhausted()

    def test_generic_9x3_chest_partial_inventory_full_replans_without_mining(self):
        box = (1, 64, 1)
        ore = (2, 64, 0)
        world = NetherWorld(items={_PICK: 1}, extra={box: "barrel", ore: "obsidian"}, observed=(box, ore))

        def partial_take(world, *, target, ops, **kwargs):
            world.items["obsidian"] = 2
            return {"done": [{"op": "take", "took": {"obsidian": 2}, "from": "container", "inventory_full": True}]}

        world.queue(
            "window_view",
            {"window": "generic_9x3", "target": "barrel", "sections": {"container": [{"name": "obsidian", "count": 4}]}},
            {"window": "generic_9x3", "target": "barrel", "sections": {"container": [{"name": "obsidian", "count": 2}]}},
        )
        world.queue("window_act", partial_take)
        with self.assertRaisesRegex(Replan, "inventory_full"):
            self.run_skill(world, count=4)
        self.assertNotIn("dig", [op for op, _ in world.calls])
        world.assert_exhausted()

    def test_dry_diamond_pick_harvest_checks_inventory_and_changed_block(self):
        ore = (2, 64, 0)
        world = NetherWorld(items={_PICK: 1}, extra={ore: "obsidian"}, observed=(ore,))
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        steps, _, state = self.run_skill(world)
        self.assertEqual([step["op"] for step in steps], ["equip", "dig"])
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(world.get_block(ore)["name"], "air")
        world.assert_exhausted()

    def test_objective_without_a_diamond_pick_does_not_dispatch_mine_obsidian(self):
        """C-1561：缺钻石/下界合金镐时不再为黑曜石白跑，即使记忆里有一个废弃门。"""
        anchor, box = (100, 64, 0), (98, 64, 1)
        road = {(x, 63, z): "stone" for x in range(9, 102) for z in range(-2, 3)}
        world = NetherWorld(extra={**road, anchor: "crying_obsidian", box: "chest"}, observed=(box,))
        world.st["is_day"] = True
        ex, state = world.session()
        memo_for(state).record_landmark("ruined_portal", anchor)
        skill, _ = RulePlanner().for_objective("form_obsidian").expand_objective_skill(state)
        self.assertNotIsInstance(skill, MineObsidian)

    def test_objective_travels_to_known_portal_and_loots_once(self):
        anchor, box = (100, 64, 0), (98, 64, 1)
        road = {(x, 63, z): "stone" for x in range(9, 102) for z in range(-2, 3)}
        world = NetherWorld(items={"diamond_pickaxe": 1},
                            extra={**road, anchor: "crying_obsidian", box: "chest"}, observed=(box,))
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ruined_portal", anchor)
        # C-1561 只拦“缺镐还去挖黑曜石”；有钻石镐时废弃门搜刮路线保持不变。
        skill = MineObsidian(count=1)

        loot = [("obsidian", 2), ("flint_and_steel", 1), ("fire_charge", 1), ("flint", 3),
                ("gold_ingot", 2), ("golden_apple", 1), ("iron_nugget", 4)]
        remaining = dict(reversed(loot))
        taken = []

        def take(w, *, target, ops, **kwargs):
            self.assertEqual(target, {"pos": list(box)})
            done = []
            for op in ops:
                item = op["item"]
                count = remaining.pop(item)
                self.assertEqual(op, {"op": "take", "from": "container", "item": item, "count": count})
                w.items[item] = count
                taken.append((item, count))
                done.append({"op": "take", "from": "container", "took": {item: count}})
            if remaining:
                w.queue("window_act", take)
            return {"done": done}

        world.queue("window_view", {"window": "chest", "sections": {
            "container": [{"name": item, "count": count} for item, count in remaining.items()],
        }})
        world.queue("window_act", take)
        steps = drive(skill, ex, state)
        moves = [s["pos"] for s in steps if s["op"] == "move_to"]
        self.assertGreater(len(moves), 1)
        self.assertTrue(all(dist(a, b) <= 28 for a, b in zip([[0.5, 64, 0.5], *moves], moves)))
        self.assertEqual(taken, loot)
        self.assertEqual({item: state.count(item) for item, _ in loot}, dict(loot))
        self.assertEqual(memo.landmarks(RUINED_PORTAL_CHEST_LOOTED), [anchor])
        self.assertFalse(memo.landmarks(RUINED_PORTAL_LOOTED))
        world.assert_exhausted()

    def test_ruined_portal_takes_short_hops_then_loots_below_the_starting_grade(self):
        anchor, box = (72, 46, 0), (70, 46, 1)
        # The direct 20–28 block corridor has no dry stance from spawn.
        # A snowy side ridge descends to the chest; nearby powder snow is not a floor.
        road = {(x, 63 - x // 4, z): "snow_block"
                for x in range(9, 74) for z in (range(3, 6) if x < 32 else range(-2, 6))}
        road.update({(x, 63, 0): "powder_snow" for x in range(9, 32)})
        world = NetherWorld(extra={**road, anchor: "crying_obsidian", box: "chest"}, observed=(box,))
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ruined_portal", anchor)
        world.queue("window_view", {"window": "chest", "sections": {
            "container": [{"name": "obsidian", "count": 1}],
        }})

        def take(w, *, target, **kwargs):
            self.assertEqual(target, {"pos": list(box)})
            self.assertLess(dist(w.st["pos"], box), 5)
            w.items["obsidian"] = 1
            return {"done": [{"op": "take", "from": "container", "took": {"obsidian": 1}}]}

        world.queue("window_act", take)
        steps = drive(MineObsidian(), ex, state)
        moves = [step["pos"] for step in steps if step["op"] == "move_to"]
        self.assertLess(dist(moves[0], [0.5, 64, 0.5]), 13)
        self.assertTrue(all(dist(a, b) <= 28 for a, b in zip([[0.5, 64, 0.5], *moves], moves)))
        self.assertTrue(all(world.get_block((floor(x), floor(y) - 1, floor(z)))["name"] in {"stone", "snow_block"}
                            for x, y, z in moves))
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(memo.landmarks(RUINED_PORTAL_CHEST_LOOTED), [anchor])
        world.assert_exhausted()

    def test_ruined_portal_travels_on_dry_land_despite_inactive_safety_intent(self):
        anchor = (24, 64, 0)
        road = {(x, 63, z): "stone" for x in range(9, 26) for z in range(-2, 3)}
        for kind in ("surface", "eat", "heal"):
            with self.subTest(kind=kind):
                world = NetherWorld(extra={**road, anchor: "crying_obsidian"})
                world.st.update(is_day=True, health=16, food=6)
                ex, state = world.session()
                state.set_safety_intent({"kind": kind, "severity": "soft"})
                memo_for(state).record_landmark("ruined_portal", anchor)

                steps = drive(visit_ruined_portal(ex, state, need_chest=False, need_frame=True), ex)

                self.assertIn("move_to", ex.acts)
                self.assertLess(dist(world.st["pos"], anchor), 4)
                self.assertNotIn("ruined_portal_route_blocked", [step["op"] for step in steps])

    def test_ruined_portal_hands_off_real_danger_and_resumes_saved_anchor(self):
        anchor, nearer_after_escape = (59, 64, 0), (3, 64, 4)
        road = {(x, 63, z): "stone" for x in range(9, 61) for z in range(-2, 3)}
        world = NetherWorld(extra={**road, anchor: "crying_obsidian", nearer_after_escape: "crying_obsidian"})
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ruined_portal", anchor)

        move = world.move_to

        def interrupt(*args, **kwargs):
            moved = move(*args, **kwargs)
            world.st["in_lava"] = True
            return moved

        with patch.object(world, "move_to", side_effect=interrupt):
            with self.assertRaises(LandmarkTravelPaused):
                drive(visit_ruined_portal(ex, state, need_chest=False, need_frame=True), ex)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertFalse(memo.is_blocked(anchor, category="landmark"))

        world.st.update(in_lava=False, pos=[0.5, 64, 0.5])
        memo.record_landmark("ruined_portal", nearer_after_escape)
        state.set_safety_intent({"kind": "surface", "severity": "urgent"})
        drive(visit_ruined_portal(ex, state, need_chest=False, need_frame=True), ex)
        self.assertLess(dist(world.st["pos"], anchor), 4)

    def test_ruined_portal_logs_unobserved_route_and_cools_without_marking_looted(self):
        anchor = (72, 64, 0)
        water = {(x, 63, z): "water" for x in range(9, 74) for z in range(-6, 7)}
        world = NetherWorld(extra={**water, anchor: "crying_obsidian"})
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ruined_portal", anchor)
        steps = drive(visit_ruined_portal(ex, state), ex)
        blocked = [step for step in steps if step["op"] == "ruined_portal_route_blocked"]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0]["cell"], list(anchor))
        self.assertIn("NoObservedWaypoint", blocked[0]["cause"])
        self.assertNotIn("window_view", ex.acts)
        self.assertFalse(memo.landmarks(RUINED_PORTAL_CHEST_LOOTED))
        self.assertFalse(memo.landmarks(RUINED_PORTAL_LOOTED))
        self.assertEqual(drive(visit_ruined_portal(ex, state), ex), [])

    def test_empty_portal_chest_search_leaves_frame_for_later_diamond_pick(self):
        anchor = (2, 65, 2)
        frame = [(-1, 64, 2), (0, 64, 2), (1, 64, 2), (2, 64, 2)]
        world = NetherWorld(observed=(anchor, *frame),
                            extra={anchor: "crying_obsidian", **dict.fromkeys(frame, "obsidian")})
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ruined_portal", anchor)

        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(count=4), ex, state)
        self.assertEqual(caught.exception.wake_on, "inventory_changed")
        self.assertEqual(memo.landmarks(RUINED_PORTAL_CHEST_LOOTED), [anchor])
        self.assertFalse(memo.landmarks(RUINED_PORTAL_LOOTED))
        self.assertEqual([args["types"] for op, args in world.calls if op == "find_blocks"], [["chest"]])
        self.assertEqual(ex.acts, [])
        self.assertIsNone(ruined_portal_site(state))
        self.assertFalse(GatherFlint(portal_only=True).can_start(state))
        self.assertTrue(LootStructure.blocked(state))

        world.items[_PICK] = 1
        state.set_inventory(world.inventory())
        self.assertEqual(ruined_portal_site(state, need_frame=True), anchor)
        world.queue("equip", _equip)
        steps = drive(MineObsidian(count=4), ex, state)
        self.assertCountEqual([tuple(step["pos"]) for step in steps if step["op"] == "dig"], frame)
        self.assertEqual(state.count("obsidian"), 4)
        self.assertEqual(sum(args["types"] == ["chest"] for op, args in world.calls if op == "find_blocks"), 1)
        self.assertEqual(memo.landmarks(RUINED_PORTAL_LOOTED), [anchor])
        self.assertIsNone(ruined_portal_site(state, need_frame=True))
        world.assert_exhausted()

    def test_legacy_chest_marker_and_partial_mining_leave_frame_available(self):
        anchor = (2, 65, 2)
        frame = [(0, 64, 2), (1, 64, 2)]
        world = NetherWorld(items={_PICK: 1}, observed=(anchor, *frame),
                            extra={anchor: "crying_obsidian", **dict.fromkeys(frame, "obsidian")})
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("ruined_portal", anchor)
        memo.record_landmark("ruined_portal_looted", anchor)  # Pre-split checkpoint.

        world.queue("equip", _equip)
        drive(MineObsidian(), ex, state)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertIsNone(ruined_portal_site(state))
        self.assertEqual(ruined_portal_site(state, need_frame=True), anchor)
        self.assertFalse(memo.landmarks(RUINED_PORTAL_LOOTED))
        self.assertNotIn(["chest"], [args["types"] for op, args in world.calls if op == "find_blocks"])
        world.assert_exhausted()

    def test_nearby_ruined_portal_mines_four_frame_obsidian_without_moving(self):
        anchor, box = (2, 65, 2), (1, 64, -1)
        frame = [(-1, 64, 2), (0, 64, 2), (1, 64, 2), (2, 64, 2)]
        world = NetherWorld(
            items={_PICK: 1}, observed=(anchor, box, *frame),
            extra={anchor: "crying_obsidian", box: "chest", **dict.fromkeys(frame, "obsidian")},
        )
        world.st["is_day"] = True
        ex, state = world.session()
        memo_for(state).record_landmark("ruined_portal", anchor)
        world.queue("window_view", {"window": "chest", "sections": {"container": []}})
        world.queue("equip", _equip)
        steps = drive(MineObsidian(count=4), ex, state)
        self.assertEqual(steps[0]["op"], "window_view")
        self.assertNotIn("move_to", ex.acts)
        self.assertCountEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], frame)
        self.assertEqual(state.count("obsidian"), 4)
        self.assertTrue(all(world.get_block(pos)["name"] == "air" for pos in frame))
        self.assertEqual(world.get_block(anchor)["name"], "crying_obsidian")
        world.assert_exhausted()

    def test_ruined_portal_trip_does_not_depart_at_night_or_below_fourteen_health(self):
        anchor = (16, 64, 0)
        road = {(x, 63, z): "stone" for x in range(9, 18) for z in range(-1, 2)}
        for day, health in ((False, 20), (True, 13)):
            with self.subTest(day=day, health=health):
                world = NetherWorld(items={_PICK: 1}, extra={**road, anchor: "crying_obsidian"})
                world.st.update(is_day=day, health=health)
                ex, state = world.session()
                memo_for(state).record_landmark("ruined_portal", anchor)
                with self.assertRaises(Replan):
                    drive(MineObsidian(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_ruined_portal_trip_takes_chest_obsidian_then_mines_frame(self):
        anchor, ore, box = (59, 64, 0), (57, 64, 1), (56, 64, -2)
        road = {(x, 63, z): "stone" for x in range(9, 61) for z in range(-2, 3)}
        world = NetherWorld(
            items={_PICK: 1, "bucket": 1},
            extra={**road, anchor: "crying_obsidian", ore: "obsidian", box: "chest"},
            observed=(ore, box),
        )
        world.st["is_day"] = True
        ex, state = world.session()
        memo_for(state).record_landmark("ruined_portal", anchor)

        def final_approach(w, *, pos, rng, **kwargs):
            self.assertEqual(rng, 0)
            self.assertLessEqual(dist(pos, [59.5, 64, 0.5]), 3)
            x, y, z = map(floor, pos)
            self.assertEqual(w.get_block((x, y - 1, z))["name"], "stone")
            self.assertEqual(w.get_block((x, y, z))["name"], "air")
            self.assertEqual(w.get_block((x, y + 1, z))["name"], "air")
            return GridWorld.move_to(w, pos=pos, rng=rng)

        def take(w, *, target, ops, **kwargs):
            self.assertEqual(target, {"pos": list(box)})
            self.assertEqual(ops, [{"op": "take", "from": "container", "item": "obsidian", "count": 1}])
            w.items["obsidian"] = 1
            return {"done": [{"op": "take", "from": "container", "took": {"obsidian": 1}}]}

        world.queue("move_to", _move, _move, final_approach)
        world.queue(
            "window_view",
            {"window": "chest", "sections": {"container": [{"name": "obsidian", "count": 1}]}},
        )
        world.queue("window_act", take)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        steps = drive(MineObsidian(count=2), ex, state)
        self.assertEqual([step["op"] for step in steps],
                         ["move_to", "move_to", "move_to", "window_view", "window_act", "equip", "dig"])
        self.assertEqual(state.count("obsidian"), 2)
        self.assertEqual(world.get_block(ore)["name"], "air")
        self.assertEqual(world.get_block(anchor)["name"], "crying_obsidian")
        world.assert_exhausted()

    def test_ruined_portal_trip_skips_out_of_range_cooled_buried_and_nether_anchors(self):
        cases = ((161, 64, "overworld", False), (20, 64, "overworld", True),
                 (20, -7, "overworld", False), (20, 64, "the_nether", False))
        for x, y, dim, cooled in cases:
            with self.subTest(x=x, y=y, dimension=dim, cooled=cooled):
                ground = {(j, 63, 0): "stone" for j in range(9, x + 1)}
                world = NetherWorld(items={_PICK: 1}, extra=ground)
                world.st["is_day"] = True
                world.st["dimension"] = dim
                ex, state = world.session()
                memo = memo_for(state)
                pos = (x, y, 0)
                memo.record_landmark("ruined_portal", pos, dimension=dim)
                if cooled:
                    memo.mark_unreachable(pos, dimension=dim, category="landmark", error_code="route_blocked",
                                          cooldown_s=120)
                with self.assertRaises(EnvBlocked) as caught:
                    drive(MineObsidian(), ex, state)
                self.assertEqual(caught.exception.missing_predicate, "safe_obsidian_source")
                self.assertEqual(ex.acts, [])

    def script_cast(self, world, lava, *, water=None, converts=True, floods=False, side_flow=None):
        source = None

        def pour(w, *, pos, item, **kwargs):
            nonlocal source
            self.assertEqual(item, "water_bucket")
            source = tuple(pos)
            if water is not None:
                self.assertEqual(source, water)
            self.assertEqual(w.get_block(source)["name"], "air")
            self.assertIn(w.get_block((source[0], source[1] - 1, source[2]))["name"], {"stone", "obsidian"})
            self.assertEqual(abs(source[0] - lava[0]) + abs(source[2] - lava[2]), 1)
            self.assertIn(source[1] - lava[1], (0, 1))
            w.blocks[source] = "water"
            w.properties[source] = {"level": 0}
            w.items["water_bucket"] -= 1
            w.items["bucket"] = w.items.get("bucket", 0) + 1
            if converts:
                w.blocks[lava] = "obsidian"
                del w.properties[lava]
                if side_flow is not None:
                    self.assertEqual(w.get_block(side_flow)["name"], "air")
                    self.assertEqual(side_flow[1], source[1])
                    self.assertEqual(abs(side_flow[0] - source[0]) + abs(side_flow[2] - source[2]), 1)
                    self.assertIn(
                        w.get_block((side_flow[0], side_flow[1] - 1, side_flow[2]))["name"],
                        {"stone", "obsidian"},
                    )
                    w.blocks[side_flow] = "water"
                    w.properties[side_flow] = {"level": 1}
            if floods:
                w.st["in_water"] = True
            return {"target": pos, "changed": True}

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual((tuple(pos), item), (source, "bucket"))
            self.assertEqual(w.get_block(source)["name"], "water")
            del w.blocks[source], w.properties[source]
            if side_flow is not None and converts:
                del w.blocks[side_flow], w.properties[side_flow]
            w.items["water_bucket"] += 1
            w.items["bucket"] -= 1
            return {"target": pos, "changed": True}

        world.queue("interact", pour, *((scoop,) if not floods else ()))

    def mine_cast_world(self, lava, *, scanned=True):
        # A two-high, stone-backed underground bank with a one-cell lava opening.
        world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1, "cobblestone": 8},
                            observed=(lava,) if scanned else ())
        world.blocks = {
            (x, y, z): "stone"
            for x in range(-2, lava[0] + 3)
            for z in range(-1, 2)
            for y in (-57, -56, -53, -52)
        }
        world.blocks[lava] = "lava"
        world.properties[lava] = {"level": 0}
        world.st.update(pos=[0.5, -55, 0.5], on_ground=True, in_water=False, in_lava=False,
                        is_day=True, time_of_day=6000)
        return world

    def test_casts_mine_lava_from_the_same_dry_stance(self):
        lava, side_flow = (3, -56, 0), (3, -55, 0)
        world = self.mine_cast_world(lava)
        self.script_cast(world, lava, side_flow=side_flow)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        ex, state = world.session()
        start = world.status()["pos"]

        steps = drive(try_cast_mine_obsidian(ex, state, state.st, 1), ex)

        self.assertTrue(any(op == "find_blocks" and "lava" in args["types"] for op, args in world.calls))
        self.assertEqual(ex.acts, ["interact", "interact", "equip", "dig"])
        self.assertEqual([step["item"] for step in steps if step["op"] == "interact"], ["water_bucket", "bucket"])
        self.assertEqual(tuple(next(step["pos"] for step in steps if step["op"] == "dig")), lava)
        self.assertEqual(world.status()["pos"], start)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("bucket"), 1)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(world.get_block(lava)["name"], "air")
        self.assertEqual(world.get_block(side_flow)["name"], "air")
        world.assert_exhausted()

    def test_mine_cast_skips_a_lava_source_over_a_deeper_lava_cell(self):
        lava, lower_lava = (3, -56, 0), (3, -57, 0)
        world = self.mine_cast_world(lava)
        world.blocks.update({lower_lava: "lava", (3, -58, 0): "stone"})
        world.properties[lower_lava] = {"level": 0}
        ex, state = world.session()

        self.assertEqual(drive(try_cast_mine_obsidian(ex, state, state.st, 1), ex), [])

        self.assertEqual(ex.acts, [])
        self.assertEqual(world.get_block(lava)["name"], "lava")
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("obsidian"), 0)

    def test_mine_cast_skips_flow_that_can_enter_the_stance(self):
        lava, flow = (3, -56, 0), (1, -55, 0)
        world = self.mine_cast_world(lava)
        world.blocks[flow] = "lava"
        world.properties[flow] = {"level": 2}
        ex, state = world.session()

        self.assertEqual(drive(try_cast_mine_obsidian(ex, state, state.st, 1), ex), [])

        self.assertEqual(ex.acts, [])
        self.assertEqual(world.get_block(lava)["name"], "lava")
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("obsidian"), 0)

    def test_water_prep_cools_unreachable_banks_and_stops_after_three_clusters(self):
        clusters = [
            [(15, 63, z) for z in range(4)],
            [(x, 63, -17) for x in range(4)],
            [(-19, 63, z) for z in range(4)],
            [(x, 63, 21) for x in range(3)],
        ]
        cooling = (9, 63, 9)
        for path_found in (False, True):
            with self.subTest(path_found=path_found):
                world = NetherWorld(items={"bucket": 1}, extra={
                    (x, 63, z): "stone" for x in range(-22, 24) for z in range(-22, 24)
                })
                world.st.update(is_day=True, time_of_day=6000, on_ground=True)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("water_source", cooling)
                memo.mark_unreachable(cooling, category="landmark", error_code="prior_failure")
                for cluster in clusters:
                    for cell in cluster:
                        world.blocks[cell] = "water"
                        memo.record_landmark("water_source", cell)
                        memo.record_seen("water", "water", cell)  # Includes cells deduped as landmarks.

                def blocked_move(*args, **kwargs):
                    if not path_found:
                        raise ApiError("path_not_found")
                    return {"pos": list(world.st["pos"])}  # Receipt did not land on the dry bank.

                with patch.object(world, "move_to", side_effect=blocked_move) as move:
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(MineObsidian(fill_bucket=True), ex, state)

                self.assertEqual(caught.exception.missing_predicate, "water_bucket")
                self.assertEqual(caught.exception.wake_on, "cooldown")
                self.assertEqual(state.count("bucket"), 1)
                self.assertLessEqual(move.call_count, 6)  # At most two bank waypoints per cluster.
                for cluster in clusters[:3]:
                    self.assertTrue(any(
                        dist(call.kwargs["pos"], cluster[0]) < 4 for call in move.call_args_list
                    ), cluster)
                    for cell in cluster:
                        self.assertTrue(memo.is_blocked(cell, category="landmark", error_code="route_blocked"), cell)
                self.assertTrue(memo.is_blocked(cooling, category="landmark", error_code="prior_failure"))
                for cell in clusters[3]:
                    self.assertFalse(memo.is_blocked(cell, category="landmark"), cell)

                # A fresh dispatch may try the fourth bank, but not the cooled banks.
                with (patch.object(world, "move_to", side_effect=blocked_move) as retry_move,
                      self.assertRaises(EnvBlocked) as retried):
                    drive(MineObsidian(fill_bucket=True), ex, state)

                self.assertEqual(retried.exception.missing_predicate, "water_bucket")
                self.assertTrue(1 <= retry_move.call_count <= 2)
                for call in retry_move.call_args_list:
                    self.assertLess(dist(call.kwargs["pos"], clusters[3][0]), 4)

    def test_surface_water_prep_skips_ledger_source_below_the_walk_layer(self):
        deep, flow = (14, 50, 0), (14, 49, 0)
        world = NetherWorld(items={_PICK: 1, "bucket": 1}, extra={deep: "water", flow: "water"},
                            observed=(deep, flow))
        world.properties.update({deep: {"level": 0}, flow: {"level": 1}})
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo_for(state).record_water_scan(
            [(deep, {"level": 0}, 14.0), (flow, {"level": 1}, 15.0)], dimension="overworld",
        )

        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(fill_bucket=True), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "water_bucket")
        moves = [args for name, args in world.calls if name == "move_to"]
        self.assertFalse(any(args.get("pos") and dist(args["pos"], deep) < 4 for args in moves), moves)
        self.assertTrue(any(args.get("radius") == 96 for name, args in world.calls if name == "find_blocks"))

    def test_water_prep_tries_next_bank_after_a_trapped_departure(self):
        first, second = (20, 63, 0), (0, 63, 22)
        ground = {(x, 63, z): "stone" for x in range(-4, 25) for z in range(-4, 25)}
        world = NetherWorld(items={_PICK: 1, "bucket": 1}, extra=ground)
        world.blocks[first] = "water"
        world.blocks[second] = "water"
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_water_scan(
            [(first, {"level": 0}, 20.0), (second, {"level": 0}, 22.0)], dimension="overworld",
        )

        with (patch.object(nether_mining, "walk_to_landmark_anchor",
                           side_effect=[_local_blocked(), iter(())]),
              patch.object(nether_mining, "_fetch_water", side_effect=lambda *args, **kwargs: iter(()))):
            with self.assertRaises(EnvBlocked) as caught:
                drive(MineObsidian(fill_bucket=True), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "water_bucket")
        # The trapped first bank is a route miss, not the end of the whole errand.
        self.assertTrue(memo.water_source_blocked(first, dimension="overworld"))
        self.assertTrue(memo.water_source_blocked(second, dimension="overworld"))

    def test_form_obsidian_fetches_water_on_land_then_casts_underground(self):
        source, flow = (7, 63, 0), (1, 63, -1)
        world = NetherWorld(items={_PICK: 1, "bucket": 2}, extra={source: "water", flow: "water"},
                            observed=(flow,))
        world.properties.update({source: {"level": 0}, flow: {"level": 1}})
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo_for(state).record_landmark("water_source", source)
        planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],)).for_objective("form_obsidian")

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual((pos, item), (list(source), "bucket"))
            self.assertEqual(w.st["pos"][1], 64)
            self.assertNotEqual(floor(w.st["pos"][0]), source[0])
            w.blocks.pop(source)
            w.items.update(bucket=1, water_bucket=1)
            return {"target": pos, "changed": True}

        world.queue("interact", scoop)
        supply, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(supply, reason)
        steps = drive(supply, ex, state)
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[-1]["op"], "interact")
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("obsidian"), 0)

        lava = (3, -56, 0)
        mine = self.mine_cast_world(lava)
        world.blocks, world.properties, world.observed = mine.blocks, mine.properties, mine.observed
        world.st.update(mine.st)
        state.set_status(world.status())
        self.script_cast(world, lava)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        harvest, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(harvest, reason)
        steps = drive(harvest, ex, state)
        self.assertEqual([s["item"] for s in steps if s["op"] == "interact"], ["water_bucket", "bucket"])
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_obsidian_water_trip_uses_river_memory_before_a_wide_scan_then_casts(self):
        world, lava, source = self.distant_water_world(60)
        ex, state = world.session()
        memo_for(state).record_biome("river", pos=source, count_sample=False)
        planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],)).for_objective("form_obsidian")

        supply, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(supply, MineObsidian, reason)
        self.assertTrue(supply.args["fill_bucket"])
        drive(supply, ex, state)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertFalse(any(op == "find_blocks" and args["radius"] == 96 for op, args in world.calls))
        self.assertEqual(world.st["pos"], [0.5, 64, 0.5])

        self.script_cast(world, lava)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        harvest, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(harvest, MineObsidian, reason)
        self.assertFalse(harvest.args["fill_bucket"])
        drive(harvest, ex, state)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_obsidian_water_trip_finds_ocean_without_memo_and_remembers_the_source(self):
        world, _, source = self.distant_water_world(80)
        ex, state = world.session()
        memo = memo_for(state)
        self.assertFalse(memo.landmarks("water_source"))
        self.assertEqual(memo.query("water"), [])

        drive(MineObsidian(fill_bucket=True), ex, state)

        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 1))
        self.assertEqual([entry.pos for entry in memo.query("water")], [source])
        self.assertEqual(world.st["pos"], [0.5, 64, 0.5])
        self.assertTrue(any(op == "find_blocks" and args["radius"] == 96 for op, args in world.calls))
        world.assert_exhausted()

    def test_water_trip_reaches_a_dry_bank_five_cells_from_a_river_hint(self):
        anchor, source = (80, 63, 0), (76, 63, 0)
        blocks = {(x, 63, z): "stone" for x in range(9, 76) for z in range(-5, 6)}
        blocks.update({(x, 63, z): "water" for x in range(76, 86) for z in range(-5, 6)})
        for ledger in (False, True):
            with self.subTest(ledger=ledger):
                world = NetherWorld(items={"bucket": 1}, extra=blocks, observed=(source,))
                world.properties.update({source: {"level": 0}, anchor: {"level": 0}})
                world.st.update(is_day=True, time_of_day=6000)
                ex, state = world.session()
                memo = memo_for(state)
                if ledger:
                    memo.confirm_water_source(anchor, dimension="overworld", access="surface")
                else:
                    memo.record_biome("river", pos=anchor, count_sample=False)

                def scoop(w, *, pos, item, **kwargs):
                    self.assertEqual((tuple(pos), item), (source, "bucket"))
                    self.assertEqual(w.st["pos"], [75.5, 64, 0.5])
                    w.items.update(bucket=0, water_bucket=1)
                    return {"target": pos, "changed": True}

                world.queue("interact", scoop)
                drive(MineObsidian(fill_bucket=True), ex, state)

                self.assertEqual(state.count("water_bucket"), 1)
                self.assertFalse(any(op == "find_blocks" and args["radius"] == 96 for op, args in world.calls))
                self.assertEqual(world.st["pos"], [0.5, 64, 0.5])
                world.assert_exhausted()

    def test_surface_water_scan_keeps_open_water_down_to_the_surface_floor(self):
        # C-1569: the floor is the Y=50 surface line, not a 12-block band below the stance.
        for feet_y, too_low, boundary in ((64, 49, 50), (59, 49, 50)):
            with self.subTest(feet_y=feet_y):
                sources = ((1, 20, 0), (2, too_low, 0), (3, boundary, 0), (6, 62, 0))
                world = NetherWorld(extra=dict.fromkeys(sources, "water"), observed=sources)
                world.properties.update({p: {"level": 0} for p in sources})
                world.st["pos"][1] = feet_y
                ex, state = world.session()

                self.assertEqual(scan_surface_water(ex, state), set(sources[2:]))
                self.assertEqual({entry.pos for entry in memo_for(state).query("water")}, set(sources[2:]))

    def test_c1569_surface_water_scan_keeps_a_valley_lake_below_the_old_band(self):
        # ep-001060 t=0.19: 8 level-0 lakes 28~51 below a Y=96 mountain spawn, all dropped.
        sources = ((5134, 68, -25569), (5158, 67, -25585), (5167, 65, -25612), (5173, 64, -25624),
                   (5181, 50, -25561), (5126, 45, -25617), (5160, 26, -25576))
        world = NetherWorld(extra=dict.fromkeys(sources, "water"), observed=sources)
        world.properties.update({p: {"level": 0} for p in sources})
        world.st["pos"] = [5120.5, 96, -25599.5]
        ex, state = world.session()

        self.assertEqual(scan_surface_water(ex, state), set(sources[:5]))
        self.assertEqual({entry.pos for entry in memo_for(state).query("water")}, set(sources[:5]))

    def test_c1569_cast_water_floor_stays_at_the_surface_line(self):
        self.assertEqual(cast_water_floor(96), 50)
        self.assertEqual(cast_water_floor(59), 50)
        self.assertEqual(cast_water_floor(120), 120 - WATER_CAST_DROP)

    def test_c1569_cast_water_ledger_keeps_a_valley_lake_below_the_old_band(self):
        world = NetherWorld(items={"bucket": 1})
        world.st["pos"] = [5120.5, 96, -25599.5]
        ex, state = world.session()
        memo = memo_for(state)
        lake, mine_water = (5134, 68, -25569), (5126, 60, -25617)
        memo.confirm_water_source(lake, dimension="overworld", access="surface")
        memo.confirm_water_source(mine_water, dimension="overworld", access="mine")

        # Old contract dropped everything below Y=84; the lake is a surface walk, mine water is not.
        self.assertEqual(cast_water_ledger(state), [lake])

    def test_water_ledger_prefers_proven_banks_over_closer_scans_of_the_same_rank(self):
        scanned, bank = (12, 56, 0), (32, 62, 0)
        for access in ("surface", "local"):
            with self.subTest(access=access):
                world = NetherWorld()
                world.st["pos"] = [0.5, 80, 0.5]
                _, state = world.session()
                memo = memo_for(state)
                memo.record_water_scan([(scanned, {"level": 0}, None)], dimension="overworld")
                memo.confirm_water_source(bank, access=access)

                self.assertEqual(list(remembered_water(state)), [bank, scanned])
                self.assertEqual(nearest_water_source(memo, state.st, "overworld", 80).pos, bank)

    def test_cast_water_ledger_ranks_proven_and_open_scan_banks_before_other_deep_hints(self):
        world = NetherWorld()
        world.st["pos"] = [0.5, 80, 0.5]
        _, state = world.session()
        memo = memo_for(state)
        other, scanned, bank, shallow = (8, 67, 0), (20, 56, 0), (32, 62, 0), (44, 79, 0)
        memo.record_water_scan([(pos, {"level": 0}, None) for pos in (other, scanned, shallow)],
                               dimension="overworld")
        memo.record_seen("water", "water", other, tag="groundwater")
        memo.confirm_water_source(bank, access="local")

        self.assertEqual(cast_water_ledger(state), [bank, shallow, scanned, other])

    def test_cast_water_waits_for_an_empty_bucket_without_scanning(self):
        world = NetherWorld(items={"lava_bucket": 1})
        ex, state = world.session()
        with self.assertRaisesRegex(EnvBlocked, "浇铸备水需要至少一个空桶") as caught:
            drive(_require_cast_water(ex, state), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "bucket")
        self.assertEqual(caught.exception.wake_on, "inventory_changed")
        self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))
        self.assertEqual(ex.acts, [])

    def test_water_trip_preserves_ambiguous_scoop_failure(self):
        world, _, source = self.distant_water_world(80)
        ex, state = world.session()
        ambiguous = Replan("interact 响应丢失且无法可靠判重，停止重试")
        ambiguous.__cause__ = ApiError("timeout")
        with patch.object(ex, "interact", side_effect=ambiguous) as interact:
            with self.assertRaises(Replan) as caught:
                drive(MineObsidian(fill_bucket=True), ex, state)
        self.assertIs(caught.exception, ambiguous)
        self.assertEqual(interact.call_args.kwargs["pos"], list(source))
        interact.assert_called_once()
        entries = memo_for(state).query("water")
        self.assertEqual([(entry.pos, entry.status, entry.water_access) for entry in entries],
                         [(source, "untested", None)])

    def test_surface_water_miss_is_not_retried_after_small_moves(self):
        flow = (5, 63, 0)
        world = NetherWorld(items={_PICK: 1, "bucket": 2}, extra={flow: "water"}, observed=(flow,))
        world.properties[flow] = {"level": 2}
        ex, state = world.session()
        planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],)).for_objective("form_obsidian")
        supply, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(supply, MineObsidian, reason)

        with self.assertRaises(EnvBlocked) as caught:
            drive(supply, ex, state)
        planner.record_environment_block(supply, caught.exception, state)
        self.assertEqual(ex.acts, [])
        self.assertIn("96", caught.exception.searched_volume)
        for x in (1.5, 2.5):
            world.st["pos"] = [x, 64, 0.5]
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            supply, reason = planner.expand_objective_skill(state)
            self.assertIsNone(supply)
            self.assertIn("浇铸需要水桶", reason)

    def test_direct_obsidian_cast_loads_water_before_taking_recorded_mine_route(self):
        world, surface_lava, _ = self.distant_water_world(80)
        del world.blocks[surface_lava]
        ex, state = world.session()
        lava = (140, -40, 0)
        memo_for(state).record_seen("lava_source", "lava", lava)

        def blocked_mine_route(ex, state, source, **_):
            self.assertEqual(source, lava)
            self.assertEqual(state.count("water_bucket"), 1)
            self.assertEqual(state.pos, [0.5, 64, 0.5])
            return iter(())

        with (patch("mcagent.skills.nether_mining.walk_recorded_lava_route", side_effect=blocked_mine_route) as route,
              self.assertRaises(EnvBlocked) as caught):
            drive(MineObsidian(), ex, state)
        route.assert_called_once()
        self.assertEqual(caught.exception.missing_predicate, "safe_obsidian_source")
        world.assert_exhausted()

    def distant_water_world(self, distance):
        lava, source, flow = (3, 63, 0), (distance, 63, 0), (9, 63, 0)
        blocks = {(x, 63, z): "stone" for x in range(9, distance) for z in range(-2, 3)}
        blocks.update({(3, 62, 0): "stone", lava: "lava", source: "water", flow: "water"})
        world = NetherWorld(items={_PICK: 1, "bucket": 2}, extra=blocks, observed=(lava, flow, source))
        world.properties.update({lava: {"level": 0}, source: {"level": 0}, flow: {"level": 2}})
        world.st.update(is_day=True, time_of_day=6000)

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual((tuple(pos), item), (source, "bucket"))
            self.assertLess(dist(w.st["pos"], source), 4)
            self.assertLess(w.st["pos"][0], distance)
            w.items.update(bucket=1, water_bucket=1)
            return {"target": pos, "changed": True}

        world.queue("interact", scoop)
        return world, lava, source

    def test_empty_bucket_does_not_start_a_distant_lava_trip(self):
        world = NetherWorld(items={_PICK: 1, "bucket": 2})
        ex, state = world.session()
        memo_for(state).record_landmark("lava_source", (30, 63, 0))

        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "water_bucket")
        self.assertEqual(ex.acts, [])

    def test_water_prep_miss_cools_across_objective_switches_and_movement(self):
        world = self.mine_cast_world((10, -56, 0))
        world.items.update(water_bucket=0, bucket=2)
        ex, state = world.session()
        now = [100.0]
        planner = RulePlanner(ledger=(GOAL_MAP["form_obsidian"],), clock=lambda: now[0])
        tactical = planner.for_objective("form_obsidian")
        skill, reason = tactical.expand_objective_skill(state)
        self.assertIsInstance(skill, MineObsidian, reason)
        self.assertTrue(skill.args["fill_bucket"])

        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        error = caught.exception
        self.assertEqual((error.missing_predicate, error.wake_on), ("water_bucket", "cooldown"))
        self.assertEqual(ex.acts, [])
        tactical.record_environment_block(skill, error, state)

        world.items["cobblestone"] += 1
        state.set_inventory(world.inventory())
        for x in (0.5, 8.5, 16.5):
            world.st["pos"] = [x, -55, 0.5]
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            skill, reason = planner.for_objective("form_obsidian").expand_objective_skill(state)
            self.assertIsNone(skill, reason)
            self.assertIn("浇铸需要水桶", reason)

        now[0] += error.retry_after_s
        planner.refresh_environment_blocks(state)
        skill, reason = planner.for_objective("form_obsidian").expand_objective_skill(state)
        self.assertIsInstance(skill, MineObsidian, reason)
        self.assertTrue(skill.args["fill_bucket"])

    def test_underground_cast_fills_bucket_before_casting(self):
        lava, supply = (3, -56, 0), (1, -55, -1)
        for block, level in (("water", 0), ("water_cauldron", 3)):
            with self.subTest(block=block):
                world = self.mine_cast_world(lava)
                world.items.update(bucket=2, water_bucket=0)
                world.blocks[supply] = block
                world.properties[supply] = {"level": level}
                world.observed += (supply,)

                def scoop(w, *, pos, item, **kwargs):
                    self.assertEqual((pos, item), (list(supply), "bucket"))
                    w.blocks[supply] = "cauldron" if block == "water_cauldron" else "air"
                    del w.properties[supply]
                    w.items.update(bucket=1, water_bucket=1)
                    return {"target": pos, "changed": True}

                world.queue("interact", scoop)
                self.script_cast(world, lava)
                world.queue("equip", _equip)
                world.queue("dig", _dig)

                steps, _, state = self.run_skill(world)
                self.assertEqual([s["item"] for s in steps if s["op"] == "interact"],
                                 ["bucket", "water_bucket", "bucket"])
                self.assertEqual(state.count("obsidian"), 1)
                self.assertEqual(state.count("water_bucket"), 1)
                world.assert_exhausted()

    def test_underground_cast_waits_if_scoop_leaves_bucket_empty(self):
        lava, supply = (3, -56, 0), (1, -55, -1)
        world = self.mine_cast_world(lava)
        world.items.update(bucket=2, water_bucket=0)
        world.blocks[supply] = "water"
        world.properties[supply] = {"level": 0}
        world.observed += (supply,)
        world.queue("interact", {"target": list(supply), "changed": False})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "water_bucket")
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("water_bucket"), 0)
        world.assert_exhausted()

    def test_mine_obsidian_casts_a_remembered_source_after_a_dry_walk(self):
        lava = (10, -56, 0)
        world = self.mine_cast_world(lava, scanned=False)
        self.script_cast(world, lava)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", lava)

        steps = drive(MineObsidian(), ex, state)

        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(tuple(next(step["pos"] for step in steps if step["op"] == "dig")), lava)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(world.get_block(lava)["name"], "air")
        world.assert_exhausted()

    def test_mine_obsidian_cuts_two_high_opening_to_remembered_source(self):
        lava = (10, -56, 0)
        world = self.mine_cast_world(lava, scanned=False)
        world.blocks.update({(4, y, z): "stone" for y in (-55, -54) for z in range(-1, 2)})
        self.script_cast(world, lava)
        world.queue("dig", _dig, _dig, _dig)
        world.queue("equip", _equip)
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", lava)

        steps = drive(MineObsidian(), ex, state)

        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "lava_tunnel"],
                         [(4, -54, 0), (4, -55, 0)])
        self.assertEqual(world.get_block((4, -56, 0))["name"], "stone")
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_casts_shallow_lava_with_carried_or_fetched_water(self):
        lava, supply = (3, 63, 0), (0, 64, 2)
        for bucket in ("water_bucket", "bucket"):
            with self.subTest(bucket=bucket):
                world = NetherWorld(
                    items={_PICK: 1, "bucket": 2 if bucket == "bucket" else 1,
                           "water_bucket": int(bucket == "water_bucket")},
                    extra={lava: "lava", (3, 62, 0): "stone", supply: "water"},
                    observed=(lava, supply),
                )
                world.properties.update({lava: {"level": 0}, supply: {"level": "0"}})

                def fetch(w, *, pos, item, **kwargs):
                    self.assertEqual((tuple(pos), item), (supply, "bucket"))
                    del w.blocks[supply], w.properties[supply]
                    w.items.update(water_bucket=1, bucket=1)
                    return {"changed": True}

                if bucket == "bucket":
                    world.queue("interact", fetch)
                self.script_cast(world, lava, water=(2, 64, 0))
                world.queue("equip", _equip)
                world.queue("dig", _dig)
                with patch("mcagent.skills.nether_mining.card_hit") as hits:
                    steps, _, state = self.run_skill(world)
                self.assertEqual([s["item"] for s in steps if s["op"] == "interact"],
                                 (["bucket"] if bucket == "bucket" else []) + ["water_bucket", "bucket"])
                self.assertTrue(any(call.args[0] == "C-591" for call in hits.call_args_list))
                self.assertEqual(state.count("obsidian"), 1)
                self.assertEqual(state.count("water_bucket"), 1)
                self.assertEqual(world.get_block(lava)["name"], "air")
                world.assert_exhausted()

    def test_deep_surface_cast_keeps_water_through_dig_and_only_picks_up_on_solid_floor(self):
        lava, floor_lava, roof, water = (3, 62, 0), (3, 61, 0), (3, 63, 0), (2, 63, 0)
        for roof_wet, floor_cools in ((True, True), (True, False), (False, False)):
            with self.subTest(roof_wet=roof_wet, floor_cools=floor_cools):
                world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1}, observed=(lava,))
                world.blocks = {
                    (0, 62, 0): "stone", (1, 62, 0): "stone", (2, 62, 0): "stone",
                    lava: "lava", floor_lava: "lava",
                }
                world.st["pos"] = [0.5, 63, 0.5]
                world.properties.update({lava: {"level": 0}, floor_lava: {"level": 0}})
                self.script_cast(world, lava, water=water, side_flow=roof if roof_wet else None)

                def break_above_lava(w, *, pos, collect, **kwargs):
                    self.assertEqual(tuple(pos), lava)
                    self.assertFalse(collect, "不许让挖掘端点自动下到尚未验证的池底拾取")
                    self.assertEqual(w.get_block(water)["name"], "water")
                    result = _dig(w, pos=pos, collect=collect, **kwargs)
                    if floor_cools:
                        w.blocks[floor_lava] = "obsidian"
                        del w.properties[floor_lava]
                    return result

                def walk(w, *, pos, **kwargs):
                    if tuple(map(floor, pos)) == lava:
                        self.assertEqual(w.get_block(floor_lava)["name"], "obsidian")
                        self.assertEqual(w.get_block(roof)["name"], "air")
                        w.items["obsidian"] = 1
                    return _move(w, pos=pos, **kwargs)

                if roof_wet:
                    world.queue("equip", _equip)
                    world.queue("dig", break_above_lava)
                if floor_cools:
                    world.queue("get_entities", {"entities": [
                        {"id": 9, "type": "item", "item": "obsidian", "pos": [3.5, 62.1, 0.5]},
                    ]})
                    world.queue("move_to", walk, walk, walk, walk, walk, walk)
                ex, state = world.session()
                with patch("mcagent.skills.nether_mining.time.sleep"):
                    if floor_cools:
                        drive(MineObsidian(), ex, state)
                    else:
                        with self.assertRaises(EnvBlocked):
                            drive(MineObsidian(), ex, state)
                        self.assertNotIn("move_to", ex.acts)
                self.assertEqual(state.count("obsidian"), int(floor_cools))
                self.assertEqual(state.count("water_bucket"), 1)
                self.assertEqual(world.get_block(lava)["name"], "air" if roof_wet else "obsidian")
                world.assert_exhausted()

    def test_solid_floor_cast_has_priority_over_a_nearer_deep_source(self):
        deep, shallow = (2, 63, 0), (3, 63, 1)
        world = NetherWorld(
            items={_PICK: 1, "bucket": 1, "water_bucket": 1}, observed=(deep, shallow),
            extra={deep: "lava", (2, 62, 0): "lava", shallow: "lava", (3, 62, 1): "stone"},
        )
        world.properties.update({p: {"level": 0} for p in (deep, shallow, (2, 62, 0))})
        self.script_cast(world, shallow)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        _, _, state = self.run_skill(world)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(world.get_block(deep)["name"], "lava")
        world.assert_exhausted()

    def test_cast_waits_for_dry_landing_after_the_downhill_step(self):
        lava, ledge, water = (3, 62, 0), (1, 63, 0), (3, 63, 1)
        world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1}, observed=(lava,))
        world.blocks = {
            (0, 63, 0): "stone", (1, 62, 0): "stone", (3, 61, 0): "stone",
            (3, 62, 1): "stone", lava: "lava",
        }
        world.properties[lava] = {"level": 0}

        pending = []
        status = world.status

        def read_status():
            return pending.pop(0) if pending else status()

        def arrive_midair(w, **kwargs):
            receipt = _move(w, **kwargs)
            above_ledge = {**w.st, "on_ground": False, "pos": [1.5, 64.01, 0.5]}
            pending.extend((above_ledge, above_ledge))
            return receipt

        world.queue("move_to", arrive_midair)
        self.script_cast(world, lava, water=water)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        with patch.object(world, "status", side_effect=read_status):
            steps, _, state = self.run_skill(world)
        self.assertEqual(tuple(steps[0]["pos"]), ledge)
        self.assertEqual(state.count("obsidian"), 1)
        world.assert_exhausted()

    def test_cast_reaches_lava_from_three_above_or_one_below_via_a_dry_ledge(self):
        for lava, water, ledge in (
            ((2, 61, 0), (2, 62, 1), (1, 63, 0)),
            ((3, 65, 1), (3, 65, 0), (1, 65, 0)),
        ):
            with self.subTest(lava=lava):
                x, y, z = lava
                footing = (ledge[0], ledge[1] - 1, ledge[2])
                world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1}, observed=(lava,))
                world.blocks = {
                    (0, 63, 0): "stone", footing: "stone", lava: "lava",
                    (x, y - 1, z): "stone", (water[0], water[1] - 1, water[2]): "stone",
                }
                world.properties[lava] = {"level": 0}
                ex, state = world.session()
                self.assertEqual(_cast_site(ex, state.st, lava), ([ledge], water))
                self.script_cast(world, lava, water=water)
                world.queue("equip", _equip)
                world.queue("dig", _dig)
                steps = drive(MineObsidian(), ex, state)
                self.assertEqual(tuple(steps[0]["pos"]), ledge)
                self.assertEqual(state.count("obsidian"), 1)
                self.assertEqual(state.count("water_bucket"), 1)
                self.assertEqual(world.get_block(lava)["name"], "air")
                world.assert_exhausted()

    def test_cast_descends_to_dry_banks_from_two_blocks_above_lava(self):
        for lava, ledges, water in (
            ((3, 62, 0), [(1, 63, 0)], (3, 63, 1)),
            ((4, 62, 0), [(1, 64, 0), (2, 62, 0)], (4, 62, 1)),
        ):
            with self.subTest(ledges=ledges):
                world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1}, observed=(lava,))
                world.blocks = {(0, 63, 0): "stone", lava: "lava"}
                world.blocks.update({(x, y - 1, z): "stone" for x, y, z in (*ledges, lava, water)})
                world.properties[lava] = {"level": 0}
                ex, state = world.session()
                self.assertEqual(_cast_site(ex, state.st, lava), (ledges, water))
                self.script_cast(world, lava, water=water)
                world.queue("equip", _equip)
                world.queue("dig", _dig)

                steps = drive(MineObsidian(), ex, state)

                self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "move_to"], ledges)
                self.assertEqual(state.count("obsidian"), 1)
                self.assertEqual(state.count("water_bucket"), 1)
                world.assert_exhausted()

    def test_cast_does_not_drop_to_a_bank_under_a_blocked_step(self):
        lava, water = (3, 62, 0), (3, 62, 1)
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                world = NetherWorld(observed=(lava,))
                world.blocks = {
                    (0, 63, 0): "stone", (1, 61, 0): "stone",
                    (3, 61, 0): "stone", (3, 61, 1): "stone", lava: "lava",
                }
                if blocked:
                    world.blocks[1, 65, 0] = "stone"
                world.properties[lava] = {"level": 0}
                ex, state = world.session()
                expected = None if blocked else ([(1, 62, 0)], water)
                self.assertEqual(_cast_site(ex, state.st, lava), expected)

    def test_failed_portal_approach_falls_back_to_known_lava_but_hurt_does_not(self):
        lava, portal = (28, 63, 0), (16, 64, 0)
        ground = {(x, 63, z): "stone" for x in range(24, 32) for z in range(-2, 3)}
        ground.update({(15, 63, 0): "stone", (17, 63, 0): "stone", portal: "crying_obsidian"})
        for hurt in (False, True):
            with self.subTest(hurt=hurt):
                world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1}, observed=(lava,),
                                    extra={**ground, lava: "lava", (28, 62, 0): "stone"})
                world.st["is_day"] = True
                world.properties[lava] = {"level": 0}
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("ruined_portal", portal)
                memo.record_seen("lava_source", "lava", lava)
                if hurt:
                    world.queue("move_to", {"interrupted_by": "hurt"})
                    with self.assertRaisesRegex(Replan, "被打断"):
                        drive(MineObsidian(), ex, state)
                    self.assertEqual(ex.acts, ["move_to"])
                    continue

                def arrive(w, *, pos, rng, **kwargs):
                    self.assertEqual(tuple(pos), (28.5, 63, 0.5))
                    return GridWorld.move_to(w, pos=[26.5, 64, 0.5], rng=rng)

                world.queue("move_to", ApiError("path_not_found"), ApiError("path_not_found"), arrive)
                self.script_cast(world, lava)
                world.queue("equip", _equip)
                world.queue("dig", _dig)
                drive(MineObsidian(), ex, state)
                self.assertTrue(memo.is_blocked(portal, category="landmark"))
                self.assertEqual(state.count("obsidian"), 1)
                self.assertEqual(state.count("water_bucket"), 1)
                world.assert_exhausted()

    def test_natural_shortfall_reuses_water_until_portal_stock_is_met(self):
        natural = (1, 64, -1)
        lavas = [(x, 63, z) for x in (5, 8, 11, 14, 17) for z in (-2, 2)][:9]
        ground = {(x, 63, z): "stone" for x in range(9, 20) for z in range(-4, 5)}
        world = NetherWorld(
            items={_PICK: 1, "bucket": 1, "water_bucket": 1},
            extra={**ground, natural: "obsidian", **{p: "lava" for p in lavas},
                   **{(x, y - 1, z): "stone" for x, y, z in lavas}},
            observed=(natural, *lavas),
        )
        world.properties.update({p: {"level": 0} for p in lavas})
        for lava in lavas:
            self.script_cast(world, lava)
        world.queue("equip", _equip)

        def collect_in_shallow_hole(w, *, pos, collect, **kwargs):
            result = _dig(w, pos=pos, collect=collect, **kwargs)
            if tuple(pos) in lavas:
                x, y, z = pos
                w.st["pos"] = [x + 0.5, y, z + 0.5]
            return result

        world.queue("dig", *([collect_in_shallow_hole] * 10))
        steps, _, state = self.run_skill(world, count=10)
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], [natural, *lavas])
        for dig in [i for i, s in enumerate(steps) if s["op"] == "dig"][1:-1]:
            self.assertEqual(steps[dig + 1]["op"], "move_to")
            self.assertEqual(steps[dig + 1]["pos"][1], 64)
        self.assertEqual(state.count("obsidian"), 10)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(BuildAndEnterPortal.blocked(state), "")
        world.assert_exhausted()

    def test_later_cast_makes_previously_unsafe_obsidian_harvestable(self):
        first, second = (3, 63, 0), (4, 63, 0)
        world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1},
                            extra={first: "lava", second: "lava", (3, 62, 0): "stone",
                                   (4, 62, 0): "stone"}, observed=(first, second))
        world.properties.update({p: {"level": 0} for p in (first, second)})
        self.script_cast(world, first)
        self.script_cast(world, second)
        world.queue("equip", _equip)
        world.queue("dig", _dig, _dig)
        steps, _, state = self.run_skill(world, count=2)
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], [second, first])
        self.assertEqual(state.count("obsidian"), 2)
        world.assert_exhausted()

    def test_cast_skips_flow_and_sources_without_dry_access(self):
        lava = (5, 63, 0)
        for level, reachable in ((4, True), (0, False)):
            with self.subTest(level=level, reachable=reachable):
                world = NetherWorld(items={_PICK: 1, "water_bucket": 1}, observed=(lava,))
                if not reachable:
                    world.blocks.clear()
                    world.blocks[(0, 63, 0)] = "stone"
                world.blocks.update({lava: "lava", (5, 62, 0): "stone"})
                world.properties[lava] = {"level": level}
                ex, state = world.session()
                with self.assertRaises(EnvBlocked):
                    drive(MineObsidian(), ex, state)
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.items["water_bucket"], 1)

    def test_unconfirmed_conversion_recovers_water_without_digging(self):
        lava = (3, 63, 0)
        world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1},
                            extra={lava: "lava", (3, 62, 0): "stone"}, observed=(lava,))
        world.properties[lava] = {"level": 0}
        self.script_cast(world, lava, converts=False)
        ex, state = world.session()
        with patch("mcagent.skills.nether_mining.time.sleep"), self.assertRaises(EnvBlocked):
            drive(MineObsidian(), ex, state)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("obsidian"), 0)
        self.assertEqual(world.get_block(lava)["name"], "lava")
        world.assert_exhausted()

    def test_cast_does_not_scoop_or_dig_from_flooded_stance(self):
        lava = (3, 63, 0)
        world = NetherWorld(items={_PICK: 1, "bucket": 1, "water_bucket": 1},
                            extra={lava: "lava", (3, 62, 0): "stone"}, observed=(lava,))
        world.properties[lava] = {"level": 0}
        self.script_cast(world, lava, floods=True)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(MineObsidian(), ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("obsidian"), 0)
        world.assert_exhausted()

    def test_mine_obsidian_skips_dig_unconfirmed_candidate_and_portal_prefers_hand_scaffold(self):
        first = (2, 64, 0)
        second = (0, 64, 2)
        world = NetherWorld(items={_PICK: 1}, extra={first: "obsidian", second: "obsidian"}, observed=(first, second))
        world.queue("equip", _equip)
        world.queue(
            "dig",
            ApiError("dig_unconfirmed", "unconfirmed", {"pos": list(first), "eye_dist": 4.5}),
            _dig,
        )
        steps, _, state = self.run_skill(world)
        self.assertEqual([s.get("error_code") for s in steps if s["op"] == "dig"], ["dig_unconfirmed", None])
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(world.get_block(first)["name"], "obsidian")
        world.assert_exhausted()

        pickless = NetherWorld(items={"obsidian": 4, "cobblestone": 1, "dirt": 1, "flint_and_steel": 1})
        _, st_pickless = pickless.session()
        self.assertIn(("dirt", 1, "borrow"), BuildAndEnterPortal.material_plan({}, st_pickless))

    def test_ore_present_without_required_pick_replans(self):
        ore = (2, 64, 0)
        world = NetherWorld(extra={ore: "obsidian"}, observed=(ore,))
        with self.assertRaisesRegex(Replan, "钻石镐"):
            self.run_skill(world)
        self.assertNotIn("dig", [op for op, _ in world.calls])

    def test_no_ordinary_ore_is_bounded_environment_failure(self):
        ore = (2, 64, 0)
        world = NetherWorld(items={_PICK: 1}, extra={ore: "crying_obsidian"}, observed=(ore,))
        with self.assertRaises(EnvBlocked) as caught:
            self.run_skill(world)
        self.assertEqual(caught.exception.missing_predicate, "safe_obsidian_source")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertIn("24 格", caught.exception.searched_volume)

    def test_lava_below_or_unloaded_neighbor_prevents_dig(self):
        ore = (2, 64, 0)
        for other in ((2, 63, 0), (3, 64, 0)):
            with self.subTest(other=other):
                world = NetherWorld(items={_PICK: 1}, extra={ore: "obsidian"}, observed=(ore,))
                if other[1] == 63:
                    world.blocks[other] = "lava"
                    world.blocks[2, 62, 0] = "lava"
                else:
                    world.unloaded.add(other)
                with self.assertRaises(EnvBlocked):
                    self.run_skill(world)
                self.assertNotIn("dig", [op for op, _ in world.calls])

    def test_fluid_cooling_needs_bucket_and_block_evidence(self):
        ore = (3, 64, 1)

        def pour(cools):
            def respond(world, *, pos, item, **kwargs):
                self.assertEqual(item, "water_bucket")
                self.assertEqual(pos, [2, 63, 1])
                world.items["water_bucket"] -= 1
                world.items["bucket"] = 1
                world.blocks[2, 64, 1] = "water"
                if cools:
                    world.blocks[3, 63, 1] = "obsidian"
                return {"changed": True}
            return respond

        for cools in (False, True):
            with self.subTest(cools=cools):
                world = NetherWorld(items={_PICK: 1, "water_bucket": 1},
                                    extra={ore: "obsidian", (3, 63, 1): "lava"}, observed=(ore,))
                world.queue("interact", pour(cools))
                if cools:
                    world.queue("equip", _equip)
                    world.queue("dig", _dig)
                    steps, _, state = self.run_skill(world)
                    self.assertEqual([step["op"] for step in steps], ["interact", "equip", "dig"])
                    self.assertEqual(state.count("obsidian"), 1)
                else:
                    with self.assertRaises(EnvBlocked):
                        self.run_skill(world)
                    self.assertNotIn("dig", [op for op, _ in world.calls])
                world.assert_exhausted()

    def test_cooling_fetches_from_water_cauldron_and_pours_to_air_cell_when_anchor_not_lower(self):
        cauldron = (1, 64, -1)
        ore = (3, 65, 1)
        world = NetherWorld(
            items={_PICK: 1, "bucket": 1},
            extra={
                cauldron: "water_cauldron",
                ore: "obsidian",
                (3, 64, 1): "lava",
                (3, 63, 1): "stone",
                (2, 64, 1): "stone",
                (4, 65, 1): "stone",
                (3, 65, 2): "stone",
                (3, 65, 0): "stone",
            },
            observed=(ore, cauldron),
        )
        world.properties[cauldron] = {"level": "3"}

        def scoop_cauldron(w, *, pos, item, **kwargs):
            self.assertEqual((pos, item), (list(cauldron), "bucket"))
            w.blocks[cauldron] = "cauldron"
            w.properties.pop(cauldron, None)
            w.items.update(bucket=0, water_bucket=1)
            return {"block": "water_cauldron", "changed": True}

        def pour_air_cell(w, *, pos, item, **kwargs):
            # Bot stands at y=64 while anchor (2, 64, 1) is also y=64: must pass target air cell [2, 65, 1]!
            self.assertEqual((pos, item), ([2, 65, 1], "water_bucket"))
            w.items.update(water_bucket=0, bucket=1)
            w.blocks[(2, 65, 1)] = "water"
            w.blocks[(3, 64, 1)] = "obsidian"
            return {"target": [2, 65, 1], "changed": True}

        world.queue("interact", scoop_cauldron, pour_air_cell)
        world.queue("equip", _equip)
        world.queue("dig", _dig)
        _, _, state = self.run_skill(world)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("bucket"), 1)
        world.assert_exhausted()

    def test_false_dig_success_without_inventory_or_block_change(self):
        ore = (2, 64, 0)
        world = NetherWorld(items={_PICK: 1}, extra={ore: "obsidian"}, observed=(ore,))
        world.queue("equip", _equip)
        world.queue("dig", {"dug": "obsidian", "gained": {"obsidian": 1}})
        with self.assertRaisesRegex(Replan, "未同时确认"):
            self.run_skill(world)
        world.assert_exhausted()

    def test_abort_after_equip_does_not_dig(self):
        ore = (2, 64, 0)
        world = NetherWorld(items={_PICK: 1}, extra={ore: "obsidian"}, observed=(ore,))
        world.queue("equip", _equip)
        ex, state = world.session()
        skill = MineObsidian()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "equip")
        skill.abort()
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.get_block(ore)["name"], "obsidian")
        world.assert_exhausted()


class ObsidianLandmarkTravelTests(unittest.TestCase):
    def test_failed_lava_pool_skips_neighbors_even_after_leaving_the_failure_chunk(self):
        world = NetherWorld()
        ex, state = world.session()
        memo = memo_for(state)
        cells = [(x, 63, z) for x in (15, 16) for z in range(5)]
        for cell in cells:
            memo.record_seen("lava_source", "lava", cell)
        memo.record_landmark("surface_lava", (17, 63, 0))

        kinds = ("lava_source", "surface_lava")
        with patch.object(world, "move_to", side_effect=ApiError("path_not_found")) as move:
            with self.assertRaises(LandmarkRouteBlocked):
                drive(goto_known_landmark_or_biome(ex, state, kinds, try_alternate_anchors=True), ex)
            move.assert_called_once()
            self.assertEqual(move.call_args.kwargs["pos"], [15.5, 63.0, 0.5])

            world.st["pos"] = [27.5, 64.0, 0.5]
            with self.assertRaises(LandmarkRouteBlocked) as blocked:
                drive(goto_known_landmark_or_biome(ex, state, kinds, try_alternate_anchors=True), ex)
            self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 120))
            move.assert_called_once()

    def test_alternate_lava_travel_stops_after_three_distinct_failed_clusters(self):
        world = NetherWorld()
        ex, state = world.session()
        memo = memo_for(state)
        cells = [(0, 63, -21), (22, 63, 0), (0, 63, 23), (-24, 63, 0)]
        for cell in cells:
            memo.record_seen("lava_source", "lava", cell)

        with patch.object(world, "move_to", side_effect=ApiError("path_not_found")) as move:
            with self.assertRaises(LandmarkRouteBlocked):
                drive(goto_known_landmark_or_biome(ex, state, "lava_source", try_alternate_anchors=True), ex)

        self.assertEqual([call.kwargs["pos"] for call in move.call_args_list],
                         [[x + 0.5, float(y), z + 0.5] for x, y, z in cells[:3]])


class PortalTests(unittest.TestCase):
    def run_skill(self, world, **kwargs):
        ex, state = world.session()
        return drive(BuildAndEnterPortal(**kwargs), ex, state), ex, state

    def test_partial_portal_survives_abort_and_checkpoint_then_resumes_and_lights(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        from mcagent.skills.nether_portal import build_pattern

        seen = _FRAME.ring[:6]
        world = NetherWorld(items=_departure_supplies(obsidian=4, dirt=1, water_bucket=1, lava_bucket=1),
                            extra=dict.fromkeys(seen, "obsidian"))
        world.blocks.update({(x, 63, z): "stone" for x in range(-4, 5) for z in range(-13, -4)})
        world.queue("place", _place, _place, _place, _place, _place)
        world.queue("dig", _dig)
        world.queue("interact", _activate(_FRAME))
        ex, state = world.session()
        flow = build_pattern(ex, state, _FRAME, stand=(0, 64, 0))
        self.assertEqual(next(flow)["pos"], list(_FRAME.ring[6]))
        flow.close()  # Safety can discard the generator at the very first placement yield.

        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "world.json"
            memo_for(state).save_checkpoint(checkpoint)
            world.st["pos"] = [0.5, 64, -11.5]
            world.move_to = lambda x=None, z=None, **kw: _move(world, x=x, z=z, **kw)
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
        self.assertFalse(BuildAndEnterPortal.blocked(state))
        planner = RulePlanner(ledger=(GOAL_MAP["enter_the_nether"],), target_goal="enter_the_nether")
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, BuildAndEnterPortal, reason)
        steps = drive(BuildAndEnterPortal(build_only=True), ex, state)
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual({tuple(s["pos"]) for s in steps if s.get("item") == "obsidian"},
                         set(_FRAME.ring[7:]))
        self.assertFalse(any(call == "find_blocks" and row["types"] == ["lava"] for call, row in world.calls))
        self.assertEqual(memo_for(state).partial_portals(dimension="overworld"), ())
        world.assert_exhausted()

    def test_partial_portal_rechecks_destroyed_blocks_and_mines_only_live_deficit(self):
        existing = _FRAME.ring[:7]
        broken = existing[6]
        ore = (1, 64, -1)
        world = NetherWorld(items={"obsidian": 3, "flint_and_steel": 1, "dirt": 1, _PICK: 1},
                            extra={**dict.fromkeys(existing[:6], "obsidian"), ore: "obsidian"},
                            observed=(*existing[:6], ore))
        world.queue("equip", _equip)
        world.queue("dig", _dig, _dig)
        world.queue("place", *([_place] * 5))
        world.queue("interact", _activate(_FRAME))
        world.move_to = lambda **kwargs: _move(world, **kwargs)
        ex, state = world.session()
        memo_for(state).record_partial_portal("overworld", _FRAME.base, _FRAME.axis, existing, stand=(0, 64, 0))

        steps = drive(BuildAndEnterPortal(build_only=True), ex, state)
        self.assertEqual([tuple(s["pos"]) for s in steps if s.get("op") == "dig"
                          and s.get("purpose") != "portal_scaffold"], [ore])
        self.assertIn(broken, {tuple(s["pos"]) for s in steps if s.get("item") == "obsidian"})
        self.assertEqual(world.items["obsidian"], 0)
        world.assert_exhausted()

    def test_unloaded_partial_frame_does_not_trigger_a_replacement_cast(self):
        existing = _FRAME.ring[:7]
        world = NetherWorld(items=_departure_supplies(obsidian=3, water_bucket=1, lava_bucket=1),
                            extra=dict.fromkeys(existing, "obsidian"))
        world.unloaded.add(existing[-1])
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_partial_portal("overworld", _FRAME.base, _FRAME.axis, existing, stand=(0, 64, 0))

        with self.assertRaises(EnvBlocked) as blocked:
            drive(BuildAndEnterPortal(build_only=True), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "partial_portal_observation")
        self.assertFalse(any(call == "find_blocks" and row["types"] == ["lava"] for call, row in world.calls))
        self.assertEqual(memo.portal_obsidian_target(), 3)

    def test_ignition_clears_partial_before_safety_can_discard_skill(self):
        world = NetherWorld(items={"flint_and_steel": 1}, extra=dict.fromkeys(_FRAME.ring, "obsidian"))
        world.queue("interact", _activate(_FRAME))
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_partial_portal("overworld", _FRAME.base, _FRAME.axis, _FRAME.ring, stand=(0, 64, 0))

        flow = BuildAndEnterPortal(build_only=True).run(ex, state)
        self.assertEqual(next(flow)["item"], "flint_and_steel")
        flow.close()
        self.assertEqual(memo.partial_portals(dimension="overworld"), ())
        self.assertTrue(memo.has_active_portal(dimension="overworld"))
        world.assert_exhausted()

    def test_gravity_floor_requires_dry_support_and_is_not_a_portal_foundation(self):
        for material, layers, support, waterlogged, loaded, safe in (
            ("sand", 1, "stone", False, True, True),
            ("sand", 2, "stone", False, True, True),
            ("red_sand", 1, "stone", False, True, True),
            ("gravel", 1, "stone", False, True, True),
            ("sand", 1, "air", False, True, False),
            ("sand", 2, "water", False, True, False),
            ("gravel", 1, "stone_slab", False, True, False),
            ("sand", 1, "stone", True, True, False),
            ("sand", 1, "stone", False, False, False),
            ("suspicious_sand", 1, "stone", False, True, False),
        ):
            with self.subTest(material=material, layers=layers, support=support,
                              waterlogged=waterlogged, loaded=loaded):
                floor_cell, support_cell = (0, 63, 0), (0, 63 - layers, 0)
                extra = {(0, 63 - i, 0): material for i in range(layers)}
                extra[support_cell] = support
                world = NetherWorld(extra=extra)
                if waterlogged:
                    world.properties[support_cell] = {"waterlogged": True}
                if not loaded:
                    world.unloaded.add(support_cell)
                ex, state = world.session()
                self.assertIs(_standing(ex, state.st), safe)
                self.assertFalse(_stable(ex, floor_cell))

    def test_supported_gravity_floor_keeps_portal_start_clearance_checks(self):
        for head, wet, safe in (("air", False, True), ("stone", False, False), ("air", True, False)):
            with self.subTest(head=head, in_water=wet):
                world = NetherWorld(extra={(0, 63, 0): "sand", (0, 62, 0): "stone", (0, 65, 0): head})
                world.st["in_water"] = wet
                ex, state = world.session()
                self.assertIs(_standing(ex, state.st, through_portal=True), safe)

    def test_portal_start_without_safe_footing_is_not_redispatched_in_same_chunk(self):
        world = NetherWorld(items=_departure_supplies(), extra={
            (x, 63, z): "stone_slab" for x, z in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        })
        world.st["is_day"] = True
        ex, state = world.session()
        now = 100.0
        planner = RulePlanner(ledger=(GOAL_MAP["enter_the_nether"],), target_goal="enter_the_nether",
                              clock=lambda: now)
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, BuildAndEnterPortal, reason)
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        planner.record_environment_block(skill, caught.exception, state)
        self.assertEqual(ex.acts, [])

        for elapsed, x in ((9, 0.6), (17, 1.5), (18, 1.5)):
            now = 100.0 + elapsed
            state.set_status({**world.status(), "pos": [x, 64, 0.5]})
            planner.refresh_environment_blocks(state)
            skill, reason = planner.expand_objective_skill(state)
            self.assertIsNone(skill, reason)
            self.assertIn("未确认主世界的安全站位", reason)

        state.set_status({**world.status(), "pos": [32.5, 64, 0.5]})
        planner.refresh_environment_blocks(state)
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, BuildAndEnterPortal, reason)

    def test_build_starts_on_supported_sand_or_recovers_from_unsafe_pose(self):
        for footing in ("airborne", "stone_slab", "sand"):
            with self.subTest(footing=footing):
                missing = _FRAME.at(0, 2)
                repair = {p: "obsidian" for p in _FRAME.ring if p != missing}
                world = NetherWorld(items={"obsidian": 1, "flint_and_steel": 1},
                                    extra=repair, observed=repair)
                world.queue("place", _place)
                world.queue("interact", _activate(_FRAME))
                ex, state = world.session()
                status = world.status
                if footing == "airborne":
                    samples = iter((False, False))
                    world.status = lambda timeout=10: {**status(timeout), "on_ground": next(samples, True)}
                else:
                    world.blocks[0, 63, 0] = footing
                    world.blocks[0, 62, 0] = "stone"

                steps = drive(BuildAndEnterPortal(build_only=True), ex, state)
                if footing == "stone_slab":
                    self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [1, 64, 0]))
                else:
                    self.assertFalse(any(step["op"] == "move_to" for step in steps))
                self.assertEqual(world.get_block(missing)["name"], "obsidian")
                entry, = memo_for(state).active_portals(dimension="overworld")
                self.assertIn(entry, (_FRAME.at(1, 1), _FRAME.at(2, 1)))
                world.assert_exhausted()

    def test_build_does_not_step_off_partial_footing_after_recent_hurt(self):
        world = NetherWorld(extra={(0, 63, 0): "stone_slab"})
        ex, state = world.session()
        with patch.object(state, "get_recent_hurt", return_value={"source": "fall"}):
            with self.assertRaisesRegex(Replan, "安全站位"):
                drive(BuildAndEnterPortal(build_only=True), ex, state)
        self.assertEqual(ex.acts, [])

    def test_casts_contained_portal_and_enters_without_mining_obsidian(self):
        self._cast_and_enter()

    def test_casts_and_enters_from_a_supported_sand_start(self):
        self._cast_and_enter(sand_start=True)

    def test_casts_with_one_bucket_and_nearby_lava_pool(self):
        for unmapped_water in (False, True):
            with self.subTest(unmapped_water=unmapped_water):
                self._cast_and_enter(pool=True, unmapped_water=unmapped_water)

    def test_casts_locally_when_the_only_recorded_pool_is_underground(self):
        for pool in (False, True):
            with self.subTest(pool=pool):
                self._cast_and_enter(pool=pool, unreachable_pool=True)

    def test_missing_last_lava_bucket_points_to_obsidian_when_no_mine_route(self):
        existing = _FRAME.ring[:-1]
        world = NetherWorld(items=_departure_supplies(obsidian=0, water_bucket=1, dirt=32),
                            extra=dict.fromkeys(existing, "obsidian"), observed=existing)
        world.blocks.update({(x, 63, z): "stone" for x in range(-10, 11) for z in range(-10, 11)})
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", (20, -20, 0))

        with self.assertRaisesRegex(EnvBlocked, "地下.*mine_obsidian") as caught:
            drive(BuildAndEnterPortal(build_only=True), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "portal_lava_sources")
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertNotIn("interact", ex.acts)
        self.assertEqual(world.get_block(_FRAME.ring[-1])["name"], "air")

    def test_blocked_food_supply_stages_cast_portal_then_crosses_after_resupply(self):
        self._cast_and_enter(pool=True, staged=True, staged_low_food=True)

    def test_focused_fed_goal_skips_expedition_food_and_enters_directly(self):
        self._cast_and_enter(pool=True, staged=True)

    def test_cast_cools_without_gateway_auto_walk_when_entering_from_positive_side(self):
        self._cast_and_enter(positive_entry=True)

    def test_cast_stops_before_pouring_water_if_hurt(self):
        self._cast_and_enter(hurt=True)

    def test_scoop_failure_does_not_discard_a_cast_cell_or_stop_portal_ignition(self):
        self._cast_and_enter(scoop_fails=True)

    def _cooling_mold(self):
        lava, back = (0, 64, 0), (0, 66, 1)
        world = NetherWorld(items={"water_bucket": 1}, extra={
            lava: "lava", back: "dirt", (0, 65, 1): "dirt", (0, 65, -1): "dirt",
            (-1, 65, 0): "dirt", (1, 65, 0): "dirt",
        })
        world.st["pos"] = [0.5, 65, -1.5]
        world.properties[lava] = {"level": 0}
        return world, lava, back

    def test_cast_rejects_top_face_before_pouring(self):
        world, lava, back = self._cooling_mold()
        old_back = (0, 65, 1)
        self.assertEqual(_gateway_pour_target(world, old_back), (0, 66, 1))
        world.st["pos"] = [0.5, 66, -0.5]
        self.assertEqual(_gateway_pour_target(world, back), (0, 67, 1))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "倒水面"):
            drive(_cool(ex, state, lava, back, (0, -1), world.status), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.get_block(lava)["name"], "lava")

    def test_cast_waits_for_obsidian_but_rejects_wrong_target_or_no_conversion(self):
        for outcome in ("delayed_obsidian", "wrong_target", "still_lava"):
            with self.subTest(outcome=outcome):
                world, lava, back = self._cooling_mold()
                water, drop = (0, 66, 0), (0, 65, 0)
                elapsed = 0.0

                def pour(w, *, pos, item, **kwargs):
                    self.assertEqual(item, "water_bucket")
                    self.assertEqual(_gateway_pour_target(w, tuple(pos)), water)
                    w.blocks[water] = "water"
                    w.properties[water] = {"level": 0}
                    w.items.update(water_bucket=0, bucket=1)
                    if outcome == "wrong_target":
                        w.blocks[lava] = "obsidian"
                        return {"target": [0, 67, 1], "changed": True}
                    return {"target": list(water), "changed": True}

                def tick(seconds):
                    nonlocal elapsed
                    elapsed += seconds
                    if outcome == "delayed_obsidian" and elapsed >= 0.3:
                        world.blocks.update({drop: "water", lava: "obsidian"})
                        world.properties[drop] = {"level": 8}

                def scoop(w, *, pos, item, **kwargs):
                    self.assertEqual((tuple(pos), item), (water, "bucket"))
                    self.assertEqual(w.get_block(lava)["name"], "obsidian")
                    self.assertEqual(w.blocks.pop(water), "water")
                    w.items.update(water_bucket=1, bucket=0)
                    return {"target": pos, "changed": True}

                world.queue("interact", pour)
                if outcome == "delayed_obsidian":
                    world.queue("interact", scoop)
                ex, state = world.session()
                flow = _cool(ex, state, lava, back, (0, -1), world.status)
                clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=tick)
                with patch("mcagent.skills.nether_cast.time", clock):
                    if outcome == "delayed_obsidian":
                        drive(flow, ex)
                        self.assertEqual(state.count("water_bucket"), 1)
                        self.assertEqual(ex.acts, ["interact", "interact"])
                    else:
                        text = "预期的流体位置" if outcome == "wrong_target" else "凝成黑曜石"
                        with self.assertRaisesRegex(Replan, text):
                            drive(flow, ex)
                        self.assertEqual(ex.acts, ["interact"])
                        self.assertAlmostEqual(elapsed, 0 if outcome == "wrong_target" else 1.5)
                world.assert_exhausted()

    def _cast_and_enter(self, *, pool=False, hurt=False, scoop_fails=False, positive_entry=False, staged=False,
                        staged_low_food=False, unreachable_pool=False, unmapped_water=False, sand_start=False):
        existing = _FRAME.ring[:2] if positive_entry else ()
        if unreachable_pool and not pool:
            existing = _FRAME.ring[:-1]  # With nine frame blocks, only one carried lava bucket is needed.
        missing = set(_FRAME.ring) - set(existing)
        # Separate sources exercise the original single-bucket molds, not the new direct sill.
        sources = ({(x, 63, z) for x in range(-4, 5, 2) for z in (5, 7)} - {(0, 63, 5)}
                   | {(3, 63, 0)}) if pool else set()
        water = (-2, 63, 1)
        world = NetherWorld(items=_departure_supplies(obsidian=0, water_bucket=0 if pool else 1,
                                                       bucket=int(pool), lava_bucket=0 if pool else len(missing), dirt=32),
                            observed=(*existing, *sources, water) if pool else existing)
        if staged:
            world.items.update(water_bucket=1, cooked_beef=0, stone_sword=1)
            world.st.update(is_day=True, time_of_day=1000)
            if staged_low_food:
                world.st["food"] = 5
        world.blocks.update({(x, 63, z): "stone" for x in range(-10, 11) for z in range(-10, 11)})
        if sand_start:
            world.blocks.update({(0, 63, 0): "sand", (0, 62, 0): "sand", (0, 61, 0): "stone"})
        floor = world.blocks.copy()
        if positive_entry:
            world.st["pos"] = [0.5, 64, 2.5]
        world.blocks.update(dict.fromkeys(existing, "obsidian"))
        for pos in sources:
            world.blocks[pos] = "lava"
            world.properties[pos] = {"level": 0}
        if pool and not staged:
            world.blocks[water] = "water"
            world.properties[water] = {"level": 0}
        fetched = set()
        poured = set()
        recovered = set()
        remaining_water = set()

        def neighbors(pos):
            x, y, z = pos
            return ((x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1))

        def bucket_action(world, *, pos, item, **kwargs):
            x, y, z = at = tuple(pos)
            if item == "lava_bucket":
                self.assertEqual(_gateway_pour_target(world, at), at)
                self.assertNotIn(at, world.blocks)
                self.assertTrue(all(cell in world.blocks for cell in (*neighbors(at), (x, y - 1, z))))
                target, old, new = at, "lava_bucket", "bucket"
                world.blocks[target] = "lava"
                world.properties[target] = {"level": 0}
                poured.add(target)
                if hurt:
                    # C-1563: fewer than 4 points is tolerated; four must still stop the pour.
                    world.st["health"] -= 4
            elif item == "water_bucket":
                target = _gateway_pour_target(world, at)
                self.assertNotIn(target, world.blocks)
                if target != at:
                    # session.js interact calls goNear(s, p, 3) before useBucket.
                    self.assertLessEqual(dist(world.st["pos"], at), 3.5)
                    lava = next(p for p in poured if world.blocks[p] == "lava")
                    lx, ly, lz = lava
                    self.assertEqual(target, (lx, ly + 2, lz))
                    drop = (lx, ly + 1, lz)
                    self.assertNotIn(drop, world.blocks)
                    self.assertTrue(all(cell in world.blocks for cell in neighbors(drop)))
                    self.assertEqual(_gateway_pour_target(world, (x, y - 1, z)), at)
                    world.blocks[lava] = "obsidian"
                    del world.properties[lava]
                else:
                    self.assertTrue(all(cell in world.blocks for cell in neighbors(target)))
                old, new = "water_bucket", "bucket"
                world.blocks[target] = "water"
                world.properties[target] = {"level": 0}
            else:
                self.assertEqual(item, "bucket")
                if at in sources:
                    self.assertEqual(world.blocks.pop(at), "lava")
                    target, old, new = at, "bucket", "lava_bucket"
                    fetched.add(at)
                else:
                    lava = (x, y - 2, z)
                    if lava in poured:
                        self.assertEqual(world.get_block(lava)["name"], "obsidian")
                        if scoop_fails and lava == _FRAME.ring[-1]:
                            remaining_water.add(at)
                            raise ApiError("cannot_interact", "fixture scoop missed the source")
                        recovered.add(at)
                    self.assertEqual(world.blocks.pop(at), "water")
                    target, old, new = at, "bucket", "water_bucket"
                    del world.properties[at]
            world.items[old] -= 1
            world.items[new] = world.items.get(new, 0) + 1
            return {"target": list(target), "changed": True}

        def cross(world, *, pos, **kwargs):
            if world.blocks.get(tuple(map(int, pos))) == "nether_portal":
                self.assertEqual({p: name for p, name in world.blocks.items() if p not in floor},
                                 {**dict.fromkeys(_FRAME.ring, "obsidian"),
                                  **dict.fromkeys(_FRAME.inside, "nether_portal"),
                                  **dict.fromkeys(remaining_water, "water")})
                return _arrive()(world, pos=pos)
            # Feet can be in the dry tread cell while the player overlaps the water next to it.
            px, py, pz = pos
            world.st["in_water"] = any(
                x - 0.3 < px < x + 1.3 and y == py and z - 0.3 < pz < z + 1.3
                for x, y, z in remaining_water
            )
            return GridWorld.move_to(world, pos=pos, **kwargs)

        if staged:
            bucket_count = 4 * len(missing)  # Two full-time buckets; no temporary water reservoir.
        else:
            bucket_count = 61 if pool else 3 * len(missing)
        world.queue("interact", *([bucket_action] * bucket_count), _activate(_FRAME))
        # Navigate the fixture normally until stepping into an actual active portal.
        world.move_to = lambda x=None, z=None, **kw: cross(world, x=x, z=z, **kw)
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"}]})
        ex, state = world.session()
        if unreachable_pool:
            memo_for(state).record_seen("lava_source", "lava", (20, -20, 0))
        if pool:
            if not unreachable_pool:
                memo_for(state).record_landmark("lava_source", (3, 63, 0))
            if not unmapped_water:
                memo_for(state).record_landmark("water_source", water)
        if hurt:
            with self.assertRaisesRegex(Replan, "已受伤"):
                drive(BuildAndEnterPortal(), ex, state, max_steps=1200)
            self.assertEqual(poured, {_FRAME.ring[0]})
            self.assertEqual(world.blocks[_FRAME.ring[0]], "lava")
            self.assertFalse(recovered)
            self.assertEqual(state.count("water_bucket"), 1)
            return
        if staged and not staged_low_food:
            planner = RulePlanner(ledger=(GOAL_MAP["enter_the_nether"],), target_goal="enter_the_nether")
            enter, reason = planner.expand_objective_skill(state)
            self.assertIsInstance(enter, BuildAndEnterPortal, reason)
            self.assertFalse(enter.args["build_only"])
            self.assertFalse(enter.args["strict_preflight"])
            self.assertTrue(enter.args["first_touch"])
            _script_first_touch_return(world)
            with patch("mcagent.skills.nether.build_nether_bunker_flow", return_value=iter(())):
                steps = drive(enter, ex, state, max_steps=1200)
            self.assertEqual(world.st["dimension"], "overworld")
            self.assertIn("portal_return", {step["op"] for step in steps})
        elif staged:
            planner = RulePlanner(ledger=(GOAL_MAP["enter_the_nether"],), target_goal="enter_the_nether")
            gather, reason = planner.expand_objective_skill(state)
            self.assertIsNotNone(gather, reason)
            self.assertEqual(gather.name, "gather_food")
            planner.record_environment_block(gather, EnvBlocked(
                "近场无食物", missing_predicate="food_source", searched_volume="近场", wake_on="food_source_moved",
            ), state)

            build, reason = planner.expand_objective_skill(state)
            self.assertIsInstance(build, BuildAndEnterPortal, reason)
            self.assertTrue(build.args["build_only"])
            staged_steps = drive(build, ex, state, max_steps=1200)
            self.assertEqual(world.st["dimension"], "overworld")
            self.assertNotIn("portal_landing", {step["op"] for step in staged_steps})
            memo = memo_for(state)
            self.assertEqual(memo.active_portals(dimension="overworld"), (_FRAME.inside[0],))
            self.assertFalse(memo.has_active_portal(dimension="the_nether"))
            world.items[_PICK] = 1
            state.set_inventory(world.inventory())
            self.assertIsNone(planner.expand_objective_skill(state)[0])

            world.observed += _FRAME.inside
            world.items["cooked_beef"] = 8
            state.set_inventory(world.inventory())
            enter, reason = planner.expand_objective_skill(state)
            self.assertIsInstance(enter, BuildAndEnterPortal, reason)
            self.assertFalse(enter.args["build_only"])
            self.assertTrue(enter.args["strict_preflight"])
            with patch("mcagent.skills.nether.build_nether_bunker_flow", return_value=iter(())):
                steps = drive(enter, ex, state)
            self.assertEqual([step["op"] for step in steps], ["move_to", "stop", "portal_landing"])
        elif unmapped_water:
            planner = RulePlanner().for_objective("enter_the_nether")
            fill, reason = planner.expand_objective_skill(state)
            self.assertIsInstance(fill, MineObsidian, reason)
            self.assertTrue(fill.args["fill_bucket"])
            drive(fill, ex, state)
            self.assertEqual(state.count("water_bucket"), 1)
            self.assertFalse(fetched | poured)

            build, reason = planner.expand_objective_skill(state)
            self.assertIsInstance(build, BuildAndEnterPortal, reason)
            _script_first_touch_return(world)
            with patch("mcagent.skills.nether.build_nether_bunker_flow", return_value=iter(())):
                steps = drive(build, ex, state, max_steps=1200)
        else:
            steps = drive(BuildAndEnterPortal(), ex, state, max_steps=1200)
        self.assertEqual(fetched, sources)
        self.assertEqual(poured, missing)
        self.assertEqual(recovered | remaining_water, {(x, y + 2, z) for x, y, z in missing})
        self.assertEqual(len(remaining_water), int(scoop_fails))
        self.assertEqual(state.count("water_bucket"), int(not scoop_fails))
        if scoop_fails:
            self.assertTrue(any(step["op"] == "portal_cast_water_pending"
                                and tuple(step["pos"]) in remaining_water for step in steps))
        self.assertFalse(state.count("obsidian"))
        landing = next(step for step in steps if step["op"] == "portal_landing")
        self.assertTrue(landing["advancement_confirmed"])
        world.assert_exhausted()

    def test_active_gate_no_materials_and_stops_before_landing_reads(self):
        world = _active_world()
        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"}]})
        steps, _, state = self.run_skill(world)
        self.assertEqual([step["op"] for step in steps], ["move_to", "stop", "portal_landing"])
        ops = [op for op, _ in world.calls]
        self.assertLess(ops.index("stop"), ops.index("destination_block"))
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(steps[-1]["result"]["pos"], [80.5, 50, -30.5])
        self.assertTrue(memo_for(state).has_active_portal(dimension="overworld"))
        self.assertEqual(ops.count("move_to"), 1)
        world.assert_exhausted()

    def test_repair_only_missing_obsidian_and_reuse_observed_frame(self):
        missing = {_FRAME.at(0, 2), _FRAME.at(3, 2)}
        repair = {p: "obsidian" for p in _FRAME.ring if p not in missing}
        world = NetherWorld(items={"obsidian": 2, "flint_and_steel": 1}, extra=repair, observed=repair)
        world.queue("place", _place, _place)
        world.queue("interact", _activate(_FRAME))
        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": []})
        steps, _, state = self.run_skill(world)
        self.assertEqual([step["op"] for step in steps], ["place", "place", "interact",
                                                          "move_to", "stop", "portal_landing"])
        self.assertEqual({tuple(step["pos"]) for step in steps if step["op"] == "place"}, missing)
        self.assertEqual(state.count("obsidian"), 0)
        self.assertFalse(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_policy_minimum_loadout_builds_ignites_and_crosses_with_bunker_enabled(self):
        world = NetherWorld(items=_departure_supplies())
        world.queue("place", *([_place] * 13))
        world.queue("dig", _dig, _dig, _dig)
        world.queue("interact", _activate(_FRAME))
        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"},
        ]})
        ex, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        planner = RulePlanner()
        # Exercise the actual portal flow. The shelter suite covers placement of the bunker.
        with patch("mcagent.skills.nether.build_nether_bunker_flow", return_value=iter(())) as bunker:
            supplement, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
            self.assertIsNone(supplement, reason)
            self.assertTrue(args["strict_preflight"])
            self.assertTrue(BuildAndEnterPortal(**args).can_start(state))
            steps = drive(BuildAndEnterPortal(**args), ex, state)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        bunker.assert_called_once()
        world.assert_exhausted()

    def test_preflight_loots_known_igniter_and_caps_lava_before_opening_chest(self):
        anchor, box, lava, cap = (2, 64, -1), (2, 64, 0), (2, 63, 1), (2, 64, 1)
        world = NetherWorld(
            items=_departure_supplies(flint_and_steel=0, flint=1, iron_ingot=1),
            extra={anchor: "crying_obsidian", box: "chest", lava: "lava"}, observed=(box,),
        )
        world.st["is_day"] = True
        ex, state = world.session()
        memo_for(state).record_landmark("ruined_portal", anchor)

        def place(w, *, item, pos, **kwargs):
            self.assertEqual(tuple(pos), cap)
            return GridWorld.place(w, item, pos, **kwargs)

        def view(w, *, target, **kwargs):
            self.assertEqual(w.get_block(cap)["name"], "cobblestone")
            self.assertEqual(target["pos"], list(box))
            return {"window": "chest", "sections": {"container": [{"name": "fire_charge", "count": 1}]}}

        def take(w, *, ops, **kwargs):
            self.assertEqual(ops, [{"op": "take", "from": "container", "item": "fire_charge", "count": 1}])
            w.items["fire_charge"] = 1
            return {"done": [{"op": "take", "from": "container", "took": {"fire_charge": 1}}]}

        world.queue("place", place)
        world.queue("window_view", view)
        world.queue("window_act", take)
        skill, reason, _ = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsInstance(skill, GatherFlint, reason)
        steps = drive(skill, ex, state)
        self.assertEqual([step["op"] for step in steps], ["place", "window_view", "window_act"])
        self.assertEqual(state.count("fire_charge"), 1)
        self.assertEqual(world.get_block(lava)["name"], "lava")
        world.assert_exhausted()

    def test_strict_preflight_and_portal_entry_with_only_fire_charge(self):
        frame = dict.fromkeys(_FRAME.ring, "obsidian")
        world = NetherWorld(
            items=_departure_supplies(flint_and_steel=0, fire_charge=1), extra=frame, observed=frame,
        )
        world.st["is_day"] = True
        world.queue("interact", _activate(_FRAME, igniter="fire_charge"))
        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"},
        ]})
        ex, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        self.assertEqual(state.count("flint_and_steel"), 0)
        self.assertTrue(nether_preflight_ready(state))
        supplement, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNone(supplement, reason)
        self.assertTrue(args["strict_preflight"])
        # Isolate ignition and traversal from the optional landing bunker.
        skill = BuildAndEnterPortal(**{**args, "auto_bunker": False})
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)
        self.assertEqual([s["op"] for s in steps], ["interact", "move_to", "stop", "portal_landing"])
        self.assertEqual(steps[0]["item"], "fire_charge")
        self.assertEqual(state.count("fire_charge"), 0)
        self.assertEqual(steps[-1]["result"]["pos"], [80.5, 50, -30.5])
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()

    def test_preflight_requests_food_by_portion_and_keeps_strict_gate_if_supply_unavailable(self):
        world = NetherWorld(items=_departure_supplies(cooked_beef=3, stone_sword=1, sweet_berries=24))
        world.st.update(is_day=True, time_of_day=1000)
        _, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        self.assertFalse(nether_preflight_ready(state))
        planner = RulePlanner()
        skill, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertEqual(skill.name, "gather_food", reason)
        self.assertEqual(skill.args["target_cooked"], 4)
        world.st.update(is_day=False, time_of_day=17000)
        state.set_status(world.status())
        skill, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNone(skill, reason)
        self.assertFalse(BuildAndEnterPortal(**args).can_start(state))

    def test_four_cooked_or_raw_portions_pass_without_gold(self):
        for food in ({"bread": 4}, {"beef": 4}, {"cooked_beef": 2, "mutton": 2}):
            with self.subTest(food=food):
                _, state = NetherWorld(items=_departure_supplies(**{"cooked_beef": 0, **food})).session()
                self.assertTrue(BuildAndEnterPortal(strict_preflight=True).can_start(state))

    def test_build_only_accepts_frame_materials_without_expedition_supplies(self):
        world = NetherWorld(items={"obsidian": 10, "flint_and_steel": 1, "dirt": 1})
        world.st.update(is_day=True, time_of_day=1000)
        _, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        planner = RulePlanner()
        build, reason, _ = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsInstance(build, BuildAndEnterPortal, reason)
        self.assertTrue(build.args["build_only"])
        self.assertFalse(BuildAndEnterPortal(strict_preflight=True).can_start(state))

    def test_preflight_nearby_backup_is_attempted_only_once_even_if_chest_open_fails(self):
        chest = (1, 64, 0)
        world = NetherWorld(extra={chest: "chest"}, items=_departure_supplies(obsidian=11, chest=1))
        world.queue("window_view", ApiError("no_window", "fixture chest failed to open"))
        ex, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        memo_for(state).set_camp([0, 64, 0], chest=chest, shelter_tier=1)
        observe_camp_deposit_access(ex, state)
        planner = RulePlanner()
        planner._portal_step_cooling(GOAL_MAP["enter_the_nether"], state)
        supplement, reason, _ = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNotNone(supplement, reason)
        self.assertEqual(supplement.name, "manage_camp_chest")
        with self.assertRaises(Replan):
            drive(supplement, ex, state)
        supplement, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNone(supplement, reason)
        self.assertTrue(BuildAndEnterPortal(**args).can_start(state))
        self.assertEqual(ex.acts, ["window/view"])
        world.assert_exhausted()

    def test_preflight_backup_keeps_the_ten_frame_blocks(self):
        chest = (1, 64, 0)
        world = NetherWorld(extra={chest: "chest"}, items=_departure_supplies(obsidian=11, golden_boots=1))
        world.queue("window_view",
                    {"window": "chest", "sections": {"container": []}},
                    {"window": "chest", "sections": {"container": [{"name": "obsidian", "count": 1}]}})

        def put(w, *, target, ops, **kwargs):
            self.assertEqual(target, {"pos": list(chest)})
            self.assertEqual(ops, [{"op": "put", "to": "container", "item": "obsidian", "count": 1}])
            w.items["obsidian"] -= 1
            return {"done": 1}

        world.queue("window_act", put)
        ex, state = world.session()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        memo_for(state).set_camp([0, 64, 0], chest=chest, shelter_tier=1)
        observe_camp_deposit_access(ex, state)
        skill, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNotNone(skill, reason)
        drive(skill, ex, state)
        self.assertFalse(skill.verify_done(state, before_counts={"obsidian": 11}))
        self.assertEqual(state.count("obsidian"), 10)
        self.assertEqual(state.count("golden_boots"), 1)
        self.assertTrue(BuildAndEnterPortal(**args).can_start(state))
        world.assert_exhausted()

    def test_preflight_skips_non_surplus_portal_stock_or_no_local_camp(self):
        chest = (1, 64, 0)
        for camp, extras in (([0, 64, 0], {}), ([40, 64, 0], {"obsidian": 11}), (None, {"chest": 1})):
            with self.subTest(camp=camp, extras=extras):
                world = NetherWorld(extra={chest: "chest"}, items=_departure_supplies(**extras))
                ex, state = world.session()
                state.completed_advancements = {"minecraft:story/enter_the_nether"}
                if camp is not None:
                    memo_for(state).set_camp(camp, chest=chest, shelter_tier=1)
                    observe_camp_deposit_access(ex, state)
                skill, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
                self.assertIsNone(skill, reason)
                self.assertTrue(BuildAndEnterPortal(**args).can_start(state))

    def test_gold_armor_is_equipped_before_traversal_or_skipped_on_item_failure(self):
        for succeeds in (True, False):
            with self.subTest(succeeds=succeeds):
                world = _active_world()
                world.items.update(_departure_supplies(golden_boots=1))
                armor = {}
                inventory = world.inventory
                world.inventory = lambda timeout=10: {**inventory(timeout), "armor": dict(armor)}

                def equip_gold(w, *, item, slot, **kwargs):
                    self.assertEqual((item, slot), ("golden_boots", "feet"))
                    armor[slot] = {"name": item, "count": 1, "slot": 36}
                    w.items[item] = 0
                    return {"equipped": armor[slot]}

                if succeeds:
                    world.queue("equip", equip_gold)
                else:
                    world.queue("equip", ApiError("missing_item", "fixture item disappeared"))
                world.queue("move_to", _arrive())
                world.queue("advancements", {"advancements": []})
                steps, _, _ = self.run_skill(world, strict_preflight=True)
                ops = [op for op, _ in world.calls]
                self.assertLess(ops.index("equip"), ops.index("move_to"))
                self.assertEqual(steps[-1]["op"], "portal_landing")
                self.assertEqual(bool(armor), succeeds)
                world.assert_exhausted()

    def test_new_gate_uses_ten_obsidian_and_reclaims_roof_support(self):
        world = NetherWorld(items={"obsidian": 10, "flint_and_steel": 1, "cobblestone": 1})
        world.queue("place", *([_place] * 13))
        world.queue("dig", _dig, _dig, _dig)
        world.queue("interact", _activate(_FRAME))
        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": []})
        steps, _, state = self.run_skill(world)
        placed = [tuple(step["pos"]) for step in steps if step["op"] == "place" and step["item"] == "obsidian"]
        self.assertEqual(set(placed), set(_FRAME.ring))
        self.assertEqual(len(placed), 10)
        self.assertEqual([s["op"] for s in steps[-4:]], ["interact", "move_to", "stop", "portal_landing"])
        self.assertEqual([s["op"] for s in steps].count("dig"), 3)
        self.assertEqual(state.count("obsidian"), 0)
        self.assertEqual(state.count("cobblestone"), 1)
        world.assert_exhausted()

    def test_unlit_frame_uses_new_igniter_without_redispatch(self):
        frame = {pos: "obsidian" for pos in _FRAME.ring}
        world = NetherWorld(items={"flint": 1, "iron_ingot": 1}, extra=frame, observed=frame)
        world.queue("craft", _craft_igniter)
        world.queue("interact", _activate(_FRAME))
        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": []})
        steps, _, state = self.run_skill(world)
        self.assertEqual(steps[0]["op"], "craft")
        self.assertEqual(steps[-1]["op"], "portal_landing")
        self.assertEqual(state.count("flint_and_steel"), 1)
        world.assert_exhausted()

    def test_new_gate_needs_actual_ten_obsidian(self):
        world = NetherWorld(items={"obsidian": 9, "flint_and_steel": 1, "cobblestone": 1})
        with self.assertRaisesRegex(Replan, "缺普通黑曜石"):
            self.run_skill(world)
        self.assertNotIn("place", [op for op, _ in world.calls])

    def test_no_safe_ground_for_build_is_environment_failure(self):
        world = NetherWorld(items={"obsidian": 10, "flint_and_steel": 1, "cobblestone": 1})
        world.blocks = {(0, 63, 0): "stone"}
        with self.assertRaises(EnvBlocked) as caught:
            self.run_skill(world)
        self.assertEqual(caught.exception.missing_predicate, "safe_portal_site")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertIn("32 格", caught.exception.searched_volume)

    def test_false_ignition_stops_before_entry(self):
        frame = {pos: "obsidian" for pos in _FRAME.ring}
        world = NetherWorld(items={"flint_and_steel": 1}, extra=frame, observed=frame)
        world.queue("interact", {"changed": True})
        with self.assertRaisesRegex(Replan, "未产生"):
            self.run_skill(world)
        self.assertNotIn("move_to", [op for op, _ in world.calls])
        world.assert_exhausted()

    def test_abort_after_portal_step_stops_and_never_trusts_receipt(self):
        world = _active_world()
        world.queue("move_to", _arrive())
        ex, state = world.session()
        skill = BuildAndEnterPortal()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "move_to")
        skill.abort()
        self.assertEqual([op for op, _ in world.calls].count("stop"), 1)
        self.assertNotIn("destination_block", [op for op, _ in world.calls])
        world.assert_exhausted()

    def test_portal_still_in_overworld_polls_at_most_twelve_times(self):
        world = _active_world()
        with patch("mcagent.skills.nether_portal.time.sleep") as wait:
            with self.assertRaises(EnvBlocked) as caught:
                self.run_skill(world)
        self.assertEqual(caught.exception.missing_predicate, "nether_transition")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertIn("12 次", caught.exception.searched_volume)
        self.assertEqual(wait.call_count, 11)
        self.assertEqual([op for op, _ in world.calls].count("stop"), 1)

    def test_no_further_motion_after_narrow_landing_or_burning(self):
        for case in ({"narrow": True}, {"on_fire": True}):
            with self.subTest(case=case):
                world = _active_world()
                world.queue("move_to", _arrive(**case))
                with self.assertRaises(Replan):
                    self.run_skill(world)
                ops = [op for op, _ in world.calls]
                self.assertEqual(ops.count("move_to"), 1)
                self.assertEqual(ops.count("stop"), 1)
                world.assert_exhausted()

    def test_currently_in_nether_at_safe_landing_uses_no_action(self):
        world = NetherWorld()
        _arrive()(world, pos=None)
        steps, ex, _ = self.run_skill(world)
        self.assertEqual(steps, [])
        self.assertEqual(ex.acts, [])

    def test_portal_waits_for_nether_ready_before_stop_and_landing_reads(self):
        world = _active_world()
        polls = {"count": 0}
        orig_status = world.status

        def enter_loading(w, *, pos, **kwargs):
            _arrive()(w, pos=pos)
            w.st["ready"] = False
            return {"dimension_changed": {"from": "overworld", "to": "the_nether"}, "pos": w.st["pos"]}

        def status_with_delayed_ready(timeout=10):
            snap = orig_status(timeout)
            if "nether" in str(snap.get("dimension")) and not snap.get("ready"):
                polls["count"] += 1
                if polls["count"] >= 2:
                    world.st["ready"] = True
                    snap["ready"] = True
            return snap

        world.status = status_with_delayed_ready
        world.queue("move_to", enter_loading)
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"},
        ]})
        with patch("mcagent.skills.nether_portal.time.sleep") as wait:
            steps, _, _ = self.run_skill(world)
        self.assertEqual([s["op"] for s in steps], ["move_to", "wait_portal", "stop", "portal_landing"])
        self.assertEqual(steps[1]["reason"], "await_nether_ready")
        self.assertEqual(wait.call_count, 1)
        world.assert_exhausted()

        loading_nether = NetherWorld()
        _arrive()(loading_nether, pos=None)
        loading_nether.st["ready"] = False
        ex2, state2 = loading_nether.session()
        self.assertTrue(BuildAndEnterPortal.blocked(state2))
        with self.assertRaisesRegex(Replan, "ready=false"):
            drive(BuildAndEnterPortal(), ex2, state2)

    def test_portal_stop_released_false_replans_before_landing_reads(self):
        world = _active_world()
        world.queue("move_to", _arrive())
        world.queue("stop", {"stopped": True, "action": "move_to", "released": False, "wait_ms": 5000})
        with self.assertRaisesRegex(Replan, "released=false"):
            self.run_skill(world)
        self.assertNotIn("destination_block", [op for op, _ in world.calls])
        world.assert_exhausted()

    def test_flint_preparation_walks_to_remote_stack_and_crafts_igniter(self):
        pos = (20, 64, 0)
        world = NetherWorld(items={"iron_ingot": 1},
                            extra={**{(x, 63, 0): "stone" for x in range(9, 22)},
                                   pos: "gravel", (20, 65, 0): "gravel"}, observed=(pos,))
        world.queue("dig", _gravel_drop("flint", expected_pos=pos))
        world.queue("craft", _craft_igniter)
        ex, state = world.session()
        self.assertTrue(BuildAndEnterPortal.blocked(state))
        skill, _, _ = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsInstance(skill, GatherFlint)
        steps = drive(skill, ex, state)
        self.assertEqual([step["op"] for step in steps][-2:], ["dig", "craft"])
        self.assertEqual(state.count("flint_and_steel"), 1)
        world.assert_exhausted()

    def test_pack_gravel_reuses_drops_until_flint_then_stops(self):
        world = NetherWorld(items={"gravel": 5})
        world.queue("place", _place, _place, _place)
        world.queue("dig", _gravel_drop("gravel"), _gravel_drop("gravel"), _gravel_drop("flint"))
        ex, state = world.session()
        steps = drive(GatherFlint(), ex, state)
        self.assertEqual([s["op"] for s in steps], ["place", "dig"] * 3)
        self.assertEqual(len({tuple(s["pos"]) for s in steps if s["op"] == "place"}), 1)
        self.assertEqual(state.count("flint"), 1)
        self.assertEqual(state.count("gravel"), 4)
        world.assert_exhausted()

    def test_missing_drop_switches_to_another_supported_cell(self):
        world = NetherWorld(items={"gravel": 5})
        world.queue("place", _place, _place, _place)
        world.queue("dig", _gravel_drop(None), _gravel_drop(None), _gravel_drop("flint"))
        ex, state = world.session()
        steps = drive(GatherFlint(), ex, state)
        self.assertEqual(len({tuple(s["pos"]) for s in steps if s["op"] == "place"}), 3)
        self.assertEqual(state.count("flint"), 1)
        self.assertEqual(state.count("gravel"), 2)
        world.assert_exhausted()

    def test_silk_touch_is_replaced_before_dig_and_auto_selection_is_locked_out(self):
        world = NetherWorld(items={"gravel": 2, "iron_shovel": 1})
        world.held = "iron_shovel"
        world.silk_touch.add("iron_shovel")
        world.queue("place", _place)
        world.queue("equip", _equip)
        world.queue("dig", _gravel_drop("flint"))
        ex, state = world.session()
        drive(GatherFlint(), ex, state)
        self.assertEqual(world.held, "gravel")
        self.assertEqual(state.count("flint"), 1)
        world.assert_exhausted()

    def test_diamond_trip_records_and_retains_close_gravel_below_cap(self):
        near, far, diamond = (2, -53, 0), (4, -53, 0), (-1, -53, 0)
        floor = {(x, -54, z): "deepslate" for x in range(-4, 6) for z in range(-4, 5)}
        for held in (15, 16):
            with self.subTest(held=held):
                world = NetherWorld(items={_PICK: 1, "gravel": held},
                                    extra={**floor, near: "gravel", far: "gravel", diamond: "deepslate_diamond_ore"},
                                    observed=(near, far, diamond))
                world.st["pos"] = [0.5, -53, 0.5]
                world.held = _PICK

                def dig_diamond(world, *, pos, **kwargs):
                    self.assertEqual(tuple(pos), diamond)
                    self.assertEqual(world.st["pos"], [0.5, -53, 0.5])
                    del world.blocks[diamond]
                    world.items["diamond"] = 1
                    return {"dug": "deepslate_diamond_ore"}

                if held < 16:
                    drop = [2.5, -53, 0.5]

                    def pick_up(world, **kwargs):
                        moved = _move(world, **kwargs)
                        if moved["pos"] == drop:
                            world.items["gravel"] += 1
                        return moved

                    world.queue("dig", _gravel_drop(None, expected_pos=near))
                    world.queue("equip", _equip, _equip)
                    world.queue("get_entities", {"entities": []},
                                {"entities": [{"id": 1, "name": "item", "item": "gravelx1", "pos": drop}]})
                    world.queue("move_to", pick_up, pick_up, pick_up, pick_up)
                world.queue("dig", dig_diamond)
                ex, state = world.session()
                drive(MineDiamond(count=1), ex, state)
                self.assertEqual(state.count("diamond"), 1)
                self.assertEqual(state.count("gravel"), 16)
                self.assertEqual(world.blocks.get(near), "gravel" if held == 16 else None)
                self.assertEqual(world.blocks.get(far), "gravel")
                if held < 16:
                    self.assertEqual([entry.pos for entry in memo_for(state).query("gravel")], [near])
                world.assert_exhausted()

    def test_flint_search_uses_observed_gravel_from_memo_without_new_scan_hit(self):
        pos = (2, 64, 0)
        world = NetherWorld(extra={pos: "gravel"})
        world.queue("dig", _gravel_drop("flint", expected_pos=pos))
        ex, state = world.session()
        memo_for(state).record_seen("gravel", "gravel", pos)
        drive(GatherFlint(), ex, state)
        self.assertEqual(state.count("flint"), 1)
        world.assert_exhausted()

    def test_flint_missing_no_gravel_is_environment_failure(self):
        world = NetherWorld()
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(GatherFlint(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "accessible_flint")
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertIn("32 格内最多 16 处", caught.exception.searched_volume)


class ObsidianMoldTests(unittest.TestCase):
    def test_casts_twice_at_one_mold_without_returning_home(self):
        from mcagent.skills.nether_obsidian_cast import cast_obsidian_in_mold

        home = (0, 64, 0)
        for carried in (1, 2):
            with self.subTest(carried=carried):
                source = (2, 63, 1)
                world = NetherWorld(items={_PICK: 1, "lava_bucket": carried,
                                           "water_bucket": 1, "cobblestone": 20})
                if carried == 1:
                    world.blocks[source] = "lava"
                    world.properties[source] = {"level": 0}
                    world.observed = (source,)
                original = world.blocks.copy()
                poured = []
                world.move_to = lambda x=None, z=None, **kw: _move(world, x=x, z=z, **kw)
                world.place = lambda item, pos, **kw: _place(world, item=item, pos=pos, **kw)
                world.dig = lambda pos, **kw: _dig(world, pos=pos, **kw)
                world.queue("equip", _equip)

                def bucket(w, *, pos, item, **kw):
                    cell = tuple(pos)
                    if item == "lava_bucket":
                        self.assertEqual(_gateway_pour_target(w, cell), cell)
                        self.assertNotIn(cell, w.blocks)
                        poured.append(cell)
                        w.blocks[cell] = "lava"
                        w.properties[cell] = {"level": 0}
                        used, gained = item, "bucket"
                    elif item == "water_bucket":
                        cell = _gateway_pour_target(w, cell)
                        x, y, z = cell
                        lava = x, y - 2, z
                        self.assertEqual(lava, poured[-1])
                        self.assertEqual(w.blocks[lava], "lava")
                        w.blocks[lava] = "obsidian"
                        del w.properties[lava]
                        w.blocks[cell] = "water"
                        w.properties[cell] = {"level": 0}
                        used, gained = item, "bucket"
                    else:
                        self.assertEqual(item, "bucket")
                        if cell == source:
                            self.assertEqual(w.blocks.pop(cell), "lava")
                            gained = "lava_bucket"
                        else:
                            self.assertEqual(w.blocks.pop(cell), "water")
                            gained = "water_bucket"
                        del w.properties[cell]
                        used = item
                    w.items[used] -= 1
                    w.items[gained] = w.items.get(gained, 0) + 1
                    return {"target": list(cell), "changed": True}

                world.queue("interact", *([bucket] * (6 + (carried == 1))))
                ex, state = world.session()
                steps = drive(cast_obsidian_in_mold(ex, state, 2), ex)
                mined = [tuple(r["pos"]) for r in steps if r["op"] == "dig" and r.get("item") == "obsidian"]
                self.assertEqual(state.count("obsidian"), 2)
                self.assertEqual(mined, [poured[0]] * 2)
                self.assertEqual(poured, mined)
                self.assertNotIn(home, [tuple(r["pos"]) for r in steps if r["op"] == "move_to"])
                self.assertEqual(state.count("water_bucket"), 1)
                self.assertEqual(world.items["cobblestone"], 20)
                if carried == 1:
                    del original[source]
                self.assertEqual(world.blocks, original)
                world.assert_exhausted()


class PoolPortalTests(unittest.TestCase):
    def test_casts_pool_sill_four_blocks_below_high_bank(self):
        start = (0, 68, -8)
        frame = Frame((-1, 64, 1), "x")
        sills = frame.ring[:2]
        world = NetherWorld(items={"water_bucket": 1}, observed=sills)
        world.blocks = {(x, 64, z): "stone" for x in range(-2, 4) for z in range(-8, 2)}
        world.blocks.update({(0, 67, -8): "stone", (0, 66, -7): "stone",
                             (0, 65, -6): "stone", (0, 65, -1): "stone"})
        world.blocks.update(dict.fromkeys(sills, "lava"))
        world.blocks.update(dict.fromkeys(frame.ring[2:], "obsidian"))
        world.properties.update(dict.fromkeys(sills, {"level": 0}))
        world.st.update(pos=[0.5, 68, -7.5], is_day=True)
        world.move_to = lambda x=None, z=None, **kw: _move(world, x=x, z=z, **kw)
        self._script_sill_water(world, sills)
        ex, state = world.session()

        flow = _cast_portal_frame_from_lava(ex, state, start, pool_only=True)
        steps = []
        for step in flow:
            steps.append(step)
            if step.get("item") == "water_bucket":
                break
        # The first pour is already visible in the world at the Safety yield boundary.
        self.assertEqual(steps[-1]["item"], "water_bucket")
        partial, = memo_for(state).partial_portals(dimension="overworld")
        self.assertEqual(partial.cells, frozenset((sills[0], *frame.ring[2:])))
        steps.extend(drive(flow, ex))
        self.assertEqual([r["pos"] for r in steps[:2]], [[0, 67, -7], [0, 66, -6]])
        self.assertTrue(all(world.blocks.get(p) == "obsidian" for p in frame.ring))
        partial, = memo_for(state).partial_portals(dimension="overworld")
        self.assertEqual(partial.frame, frame)
        self.assertEqual(partial.cells, frozenset(frame.ring))
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertNotIn("place", ex.acts)
        world.assert_exhausted()

    def test_partial_pool_frame_resumes_at_the_remaining_lava_sill(self):
        frame = Frame((-1, 64, 1), "x")
        sill = frame.ring[1]
        missing = frame.ring[-1]
        placed = tuple(p for p in frame.ring if p not in (sill, missing))
        world = NetherWorld(items={"flint_and_steel": 1, "water_bucket": 1, "obsidian": 1}, observed=(sill,))
        world.blocks = {(x, 64, z): "stone" for x in range(-2, 4) for z in range(-8, 2)}
        world.blocks.update({(0, 65, -2): "stone", (1, 65, -1): "stone", (0, 65, -1): "stone"})
        world.blocks.update(dict.fromkeys(placed, "obsidian"))
        world.blocks[sill] = "lava"
        world.properties[sill] = {"level": 0}
        world.st.update(pos=[0.5, 65, 0.5], is_day=True)
        world.move_to = lambda x=None, z=None, **kw: _move(world, x=x, z=z, **kw)
        world.queue("place", _place)
        self._script_sill_water(world, (sill,), then=(_activate(frame),))
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_partial_portal("overworld", frame.base, frame.axis, placed, stand=(0, 65, 0))
        memo.record_seen("lava_source", "lava", sill)

        steps = drive(BuildAndEnterPortal(build_only=True), ex, state)
        self.assertEqual([step["item"] for step in steps if step["op"] == "interact"],
                         ["water_bucket", "bucket", "flint_and_steel"])
        self.assertEqual(world.blocks[sill], "obsidian")
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "place"], [missing])
        self.assertEqual(memo.partial_portals(dimension="overworld"), ())
        world.assert_exhausted()

    def test_plans_pool_sill_from_a_seven_step_bank_two_levels_down(self):
        from mcagent.skills.nether_cast_pool import plan_pool_bottom

        start, sill = (0, 68, -8), (0, 64, 1)
        bank, water = (0, 66, -1), (0, 65, 0)
        route = [(0, 67, -7), *((0, 66, z) for z in range(-6, 0))]
        world = NetherWorld(items={"water_bucket": 1})
        world.blocks = {(x, y - 1, z): "stone" for x, y, z in (start, *route)}
        world.blocks.update({(0, 64, -1): "stone", (0, 64, 0): "stone", sill: "lava"})
        world.properties[sill] = {"level": 0}
        world.st.update(pos=[0.5, 68, -7.5], is_day=True)
        ex, state = world.session()

        self.assertEqual(plan_pool_bottom(ex, state, start, (sill,), None),
                         [(sill, water, bank, bank, None, route)])

    def test_cast_guard_rechecks_same_dry_stance_after_landing(self):
        world = NetherWorld()
        ex, state = world.session()
        world.queue("status", {**world.st, "on_ground": False}, world.st)

        status = _guard(ex, state, (0, 64, 0), 20)

        self.assertTrue(status["on_ground"])
        world.assert_exhausted()

    def test_cast_guard_rejects_hurt_wet_far_or_unsupported_landings(self):
        for change in ({"health": 16}, {"in_water": True}, {"pos": [4.6, 64, 0.5]}, {}):
            with self.subTest(change=change):
                world = NetherWorld()
                if not change:
                    del world.blocks[0, 63, 0]
                ex, state = world.session()
                world.queue("status", {**world.st, "on_ground": False}, {**world.st, **change})

                with self.assertRaisesRegex(Replan, "站位不稳"):
                    _guard(ex, state, (0, 64, 0), 20)
                world.assert_exhausted()

    def test_cast_guard_keeps_a_near_dry_stance_and_minor_damage(self):
        # C-1563: a gateway placement can step the bot 1-3 cells; only >=4 damage aborts.
        for change, shifted in (({"pos": [1.5, 64, 0.5]}, True), ({"health": 19}, False),
                                ({"pos": [2.5, 64, 1.5], "health": 19}, True)):
            with self.subTest(change=change):
                world = NetherWorld()
                ex, state = world.session()
                world.queue("status", {**world.st, "on_ground": False}, {**world.st, **change})

                status = _guard(ex, state, (0, 64, 0), 20)

                self.assertEqual(_cell(status["pos"]) != (0, 64, 0), shifted)
                world.assert_exhausted()

    def test_casts_ten_block_frame_below_a_high_pool_bank(self):
        self._cast_high_bank_portal(64)

    def test_casts_and_enters_from_one_block_above_a_deep_lava_pool(self):
        self._cast_high_bank_portal(63)

    def _cast_high_bank_portal(self, height):
        start = (4, height, 3)
        frame = Frame((-1, 62, 3), "x")
        sills = frame.ring[:2]
        for blocked in (False, True) if height == 64 else (False,):
            with self.subTest(blocked=blocked):
                pool = {(x, 62, z) for x in range(2) for z in range(3, 7)}
                floor_blocks = {(x, 62, z): "stone" for x in range(-9, 10) for z in range(-6, 9)}
                floor_blocks.update({(4, 63, 3): "stone"})
                floor_blocks.update({(x, y, z): "stone" for x, z in ((3, 3), (5, 3), (4, 4))
                                     for y in range(height, 66)})
                cover = {}
                if height == 63:
                    del floor_blocks[4, 63, 3]
                    floor_blocks.update(dict.fromkeys(((x, 61, z) for x, _, z in pool), "lava"))
                    cover = {frame.at(0, 1): "tall_grass", frame.at(0, 2): "tall_grass",
                             frame.at(3, 1): "snow"}
                items = (_departure_supplies(obsidian=0, water_bucket=1, lava_bucket=8, dirt=32)
                         if height == 63 else {"water_bucket": 1, "lava_bucket": 8,
                                               "cobblestone": 32, "iron_pickaxe": 1})
                world = NetherWorld(items=items, observed=(*sills, *sorted(pool - set(sills))))
                world.blocks = {**floor_blocks, **dict.fromkeys(pool, "lava"), **cover}
                world.properties.update(dict.fromkeys(pool, {"level": 0}))
                world.st.update(pos=[4.5, height, 3.5], is_day=True)
                if blocked:
                    world.blocks[4, 65, 2] = "stone"  # Leaves two clear cells on the lower tread only.
                ex, state = world.session()

                def move(x=None, z=None, *, pos, **kwargs):
                    before, dest = (tuple(map(floor, p)) for p in (world.st["pos"], pos))
                    if world.blocks.get(dest) == "nether_portal":
                        self.assertTrue(all(world.blocks.get(p) == "obsidian" for p in frame.ring))
                        return _arrive()(world, pos=pos)
                    self.assertEqual(abs(before[0] - dest[0]) + abs(before[2] - dest[2]),
                                     int(before != dest))
                    self.assertLessEqual(abs(before[1] - dest[1]), 1)
                    px, py, pz = dest
                    self.assertIn(world.blocks.get((px, py - 1, pz)), ("stone", "cobblestone", "obsidian", "dirt"))
                    self.assertNotIn(dest, world.blocks)
                    self.assertNotIn((px, py + 1, pz), world.blocks)
                    return _move(world, pos=pos, **kwargs)

                def mold_bucket(w, *, pos, item, **kwargs):
                    cell = tuple(pos)
                    if item == "lava_bucket":
                        self.assertIn(cell, frame.ring[2:])
                        self.assertEqual(_gateway_pour_target(w, cell), cell)
                        self.assertNotIn(cell, w.blocks)
                        above = cell[0], cell[1] + 1, cell[2]
                        if above in cover:
                            self.assertNotIn(above, w.blocks)
                        old, new, target = item, "bucket", cell
                        w.blocks[cell], w.properties[cell] = "lava", {"level": 0}
                    elif item == "water_bucket":
                        target = _gateway_pour_target(w, cell)
                        tx, ty, tz = target
                        lava = tx, ty - 2, tz
                        self.assertIn(lava, frame.ring[2:])
                        self.assertEqual(w.blocks[lava], "lava")
                        w.blocks[lava] = "obsidian"
                        w.properties.pop(lava)
                        self.assertNotIn(target, w.blocks)
                        w.blocks[target], w.properties[target] = "water", {"level": 0}
                        old, new = item, "bucket"
                    else:
                        self.assertEqual(w.blocks.pop(cell), "water")
                        w.properties.pop(cell)
                        old, new, target = "bucket", "water_bucket", cell
                    w.items[old] -= 1
                    w.items[new] = w.items.get(new, 0) + 1
                    return {"target": list(target), "changed": True}

                world.move_to = move
                world.place = lambda item, pos, **kw: _place(world, item=item, pos=pos, **kw)
                world.dig = lambda pos, **kw: _dig(world, pos=pos, **kw)
                after_mold = (_activate(frame),) if height == 63 else ()
                self._script_sill_water(world, sills, then=(*(mold_bucket,) * 24, *after_mold))
                if height == 63:
                    world.queue("advancements", {"advancements": [
                        {"id": "minecraft:story/enter_the_nether", "status": "completed"}]})
                    flow = BuildAndEnterPortal()
                else:
                    flow = _cast_portal_frame_from_lava(ex, state, start)
                if blocked:
                    with self.assertRaisesRegex(EnvBlocked, "铸门位置"):
                        drive(flow, ex)
                    self.assertEqual(ex.acts, [])
                    continue
                steps = drive(flow, ex, state, max_steps=600)
                self.assertEqual(steps[0]["pos"], [4, 63, 2])
                if height == 63:
                    self.assertTrue(steps[-1]["advancement_confirmed"])
                    self.assertTrue(cover.keys() <= {tuple(step["pos"]) for step in steps if step["op"] == "dig"})
                    self.assertEqual(world.items["dirt"], 32)
                else:
                    self.assertEqual({p for p, name in world.blocks.items() if name == "obsidian"}, set(frame.ring))
                self.assertEqual(state.count("water_bucket"), 1)
                self.assertEqual(world.items["cobblestone"], 32)
                world.assert_exhausted()

    def test_collects_lava_via_a_dry_slope_and_returns_to_work_height(self):
        home, tread, bank, source = (0, 64, 0), (1, 63, 0), (2, 62, 0), (5, 62, 0)
        saved_bank = (3, 62, 0)
        world = NetherWorld(items={"bucket": 1})
        world.blocks = {(0, 63, 0): "stone", (1, 62, 0): "stone", (2, 61, 0): "stone",
                        (3, 61, 0): "stone", source: "lava"}
        world.properties[source] = {"level": 0}

        def scoop(w, *, pos, item, **kwargs):
            self.assertEqual(w.st["pos"], [3.5, 62, 0.5])
            self.assertEqual((pos, item), (list(source), "bucket"))
            del w.blocks[source], w.properties[source]
            w.items.update(bucket=0, lava_bucket=1)
            return {"target": pos, "changed": True}

        world.queue("move_to", *([_move] * 6))
        world.queue("interact", scoop)
        ex, state = world.session()
        self.assertEqual(list(_source_routes(ex, home, [source], state.st, {bank})), [])
        self.assertEqual(list(_source_routes(ex, home, [source], state.st, set())),
                         [(source, [tread, bank])])
        rows = list(_source_routes(ex, home, [source], state.st, set(), {source: saved_bank}))
        steps = drive(_collect_lava(ex, state, home, rows, 20), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "move_to"],
                         [tread, bank, saved_bank, bank, tread, home])
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_underground_pool_uses_recorded_dry_tread(self):
        start, bank, source = (0, -19, 0), (1, -19, 0), (4, -20, 0)
        floor_blocks = {(x, -20, 0): "stone" for x in range(4)}
        world = NetherWorld(extra={**floor_blocks, source: "lava"})
        world.st.update(pos=[0.5, -19, 0.5], is_day=True)
        world.properties[source] = {"level": 0}

        def press(w, *, forward, **keys):
            self.assertTrue(forward)
            w.st["pos"] = [1.5, -19, 0.5]
            return {}

        world.queue("control", press, {})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(start, lowest_pos=bank, route=(start, bank))
        memo.record_seen("lava_source", "lava", source)

        def approach():
            self.assertEqual((yield from approach_lava_pool(ex, state, start)), bank)

        drive(approach(), ex)
        self.assertEqual(ex.acts, ["control", "control"])
        self.assertEqual(state.pos, [1.5, -19, 0.5])
        world.assert_exhausted()

    def test_far_underground_pool_casts_after_a_partial_footing_waypoint(self):
        frame = Frame((40, -53, 1), "x")
        sills = frame.ring[:2]
        left = sills[0]
        floor_blocks = {(x, -53, z): "deepslate" for x in range(45) for z in (-2, -1, 0, 1)}
        floor_blocks.update({(x, -52, -1): "deepslate" for x in (41, 42)})
        world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1},
                            extra={**floor_blocks, **dict.fromkeys(sills, "lava"),
                                   **dict.fromkeys(frame.ring[2:], "obsidian")},
                            observed=frame.ring)
        world.st.update(pos=[0.5, -52, 0.5], is_day=True)
        world.properties.update(dict.fromkeys(sills, {"level": 0}))
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("lava_source", "lava", left, dimension="the_nether")
        self.assertTrue(BuildAndEnterPortal.blocked(state))
        memo.record_seen("lava_source", "lava", left, dimension="overworld")
        self.assertFalse(BuildAndEnterPortal.blocked(state))

        transit = []

        def move(x=None, z=None, *, pos, **kwargs):
            cell = tuple(map(floor, pos))
            if world.blocks.get(cell) == "nether_portal":
                return _arrive()(world, pos=pos)
            self.assertNotIn(cell, sills)
            receipt = _move(world, x=x, z=z, pos=pos, **kwargs)
            if not transit:
                bx, by, bz = cell
                self.assertGreater(dist(pos, left), 4)
                world.blocks[bx, by - 1, bz] = "stone_slab"
                transit.append(cell)
            return receipt

        world.move_to = move
        self._script_sill_water(world, sills, then=(_activate(frame),))
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"}]})
        steps = drive(BuildAndEnterPortal(), ex, state)
        first_pour = next(i for i, step in enumerate(steps) if step["op"] == "interact")
        banks = [step["pos"] for step in steps[:first_pour]
                 if step.get("landmark") == "lava_source" and step["op"] == "move_to"]
        self.assertEqual(tuple(map(floor, banks[0])), transit[0])
        self.assertGreaterEqual(len(banks), 2)
        self.assertLessEqual(dist(banks[-1], (41.5, -52.5, 1.5)), 4)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_surface_pool_hurt_interrupt_resumes_and_allows_casting(self):
        start = (0, 64, 0)
        frame = Frame((40, 63, 1), "x")
        sills = frame.ring[:2]
        for build in (False, True):
            with self.subTest(build=build):
                ground = {(x, 63, z): "stone" for x in range(45) for z in (-2, -1, 0, 1)}
                ground.update({(x, 64, -1): "stone" for x in (41, 42)})
                world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1},
                                    extra={**ground, **dict.fromkeys(sills, "lava"),
                                           **dict.fromkeys(frame.ring[2:], "obsidian")},
                                    observed=frame.ring)
                world.st["is_day"] = True
                world.properties.update(dict.fromkeys(sills, {"level": 0}))
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_seen("lava_source", "lava", sills[0])

                def move(x=None, z=None, *, pos, stop_on=None, **kwargs):
                    if world.st["health"] == 20:
                        world.st.update(health=19.14, pos=[3.5, 64, 0.5])
                        state.last_hurt_at += 1
                        # Client.move_to's default, per §4: stop on hurt or death.
                        if stop_on is None or "hurt" in stop_on:
                            raise ApiError("interrupted", extra={"cause": "hurt", "health": 19.14,
                                                                 "pos": world.st["pos"]})
                    return _move(world, pos=pos, **kwargs)

                world.move_to = move
                if build:
                    self._script_sill_water(world, sills, then=(_activate(frame),))
                    drive(BuildAndEnterPortal(build_only=True), ex, state)
                    self.assertTrue(memo.has_active_portal(dimension="overworld"))
                    self.assertTrue(all(world.blocks.get(p) == "obsidian" for p in frame.ring))
                else:
                    def approach():
                        bank = yield from approach_lava_pool(ex, state, start)
                        self.assertEqual(bank, _cell(state.pos))
                        self.assertLessEqual(dist(state.pos, sills[0]), 4)
                        self.assertTrue(_work_standing(ex, state.st, force=True))

                    drive(approach(), ex)
                self.assertEqual(state.hp, 19.14)
                world.assert_exhausted()

    def test_pool_travel_rejects_water_damage_and_unsafe_final_bank(self):
        for failure in ("water", "hurt", "low_hp", "preempt", "bank"):
            with self.subTest(failure=failure):
                anchor = (40, 63, 0)
                ground = {(x, 63, z): "stone" for x in range(45) for z in (-1, 0, 1)}
                world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1},
                                    extra={**ground, anchor: "lava"})
                world.st["is_day"] = True
                if failure == "low_hp":
                    world.st["health"] = 12
                world.properties[anchor] = {"level": 0}
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_seen("lava_source", "lava", anchor)

                def move(x=None, z=None, *, pos, **kwargs):
                    receipt = _move(world, x=x, z=z, pos=pos, **kwargs)
                    if failure == "water":
                        world.st["in_water"] = True
                    elif failure in ("hurt", "low_hp"):
                        world.st["health"] -= 5 if failure == "hurt" else 1
                        state.last_hurt_at += 1
                    elif failure == "preempt":
                        ex._preempt_epoch += 1
                    elif dist(pos, anchor) <= 4:
                        bx, by, bz = map(floor, pos)
                        world.blocks[bx, by - 1, bz] = "stone_slab"
                    return receipt

                world.move_to = move
                with self.assertRaisesRegex(Replan, "站位不稳"):
                    drive(BuildAndEnterPortal(build_only=True), ex, state)
                self.assertEqual(ex.acts, ["move_to"] * (2 if failure == "bank" else 1))
                self.assertFalse(memo.is_blocked(anchor, category="landmark"))

    def test_blocked_underground_route_cools_the_pool_cluster(self):
        start = (0, -52, 0)
        sills = ((20, -53, 0), (21, -53, 0), (-20, -53, 0))
        ground = {(x, -53, z): "deepslate" for x in range(-23, 24) for z in (-1, 0, 1)}
        world = NetherWorld(extra={**ground, **dict.fromkeys(sills, "lava")})
        world.st.update(pos=[0.5, -52, 0.5], is_day=True)
        world.properties.update(dict.fromkeys(sills, {"level": 0}))
        ex, state = world.session()
        memo = memo_for(state)
        for sill in sills:
            memo.record_seen("lava_source", "lava", sill)
        with patch.object(world, "move_to", side_effect=ApiError("path_not_found")) as move:
            with self.assertRaises(LandmarkRouteBlocked):
                drive(approach_lava_pool(ex, state, start), ex)
            self.assertEqual(move.call_count, 2)
            self.assertTrue(all(memo.is_blocked(sill, category="landmark") for sill in sills))
            with self.assertRaises(LandmarkRouteBlocked):
                drive(approach_lava_pool(ex, state, start), ex)
            self.assertEqual(move.call_count, 2)

    def test_existing_sill_sources_only_need_water(self):
        from mcagent.skills.nether_cast_pool import cast_pool_bottom, plan_pool_bottom

        start = (0, 64, 0)
        sills = ((0, 63, 1), (1, 63, 1))
        world = NetherWorld(items={"water_bucket": 1, "dirt": 1}, extra=dict.fromkeys(sills, "lava"))
        world.properties.update(dict.fromkeys(sills, {"level": 0}))
        ex, state = world.session()
        plan = plan_pool_bottom(ex, state, start, sills, "dirt")
        self.assertIsNotNone(plan)
        world.move_to = lambda x=None, z=None, **kwargs: _move(world, x=x, z=z, **kwargs)
        world.place = lambda item, pos, **kwargs: _place(world, item=item, pos=pos, **kwargs)
        world.dig = lambda pos, **kwargs: _dig(world, pos=pos, **kwargs)
        self._script_sill_water(world, sills)
        drive(cast_pool_bottom(ex, state, start, plan, "dirt"), ex)
        self.assertEqual([world.blocks[p] for p in sills], ["obsidian", "obsidian"])
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("lava_bucket"), 0)
        world.assert_exhausted()

    def test_pool_sill_water_uses_a_dry_upper_bank_and_returns(self):
        from mcagent.skills.nether_cast_pool import cast_pool_bottom, plan_pool_bottom

        start, tread, bank = (-2, 63, -1), (-1, 63, -1), (0, 64, -1)
        sill, water = (0, 62, 1), (0, 63, 0)
        for ceiling in ("air", "stone"):
            with self.subTest(ceiling=ceiling):
                world = NetherWorld(items={"water_bucket": 1})
                world.st["pos"] = [-1.5, 63, -0.5]
                world.blocks = {sill: "lava", (0, 61, 1): "lava", (0, 62, 0): "stone",
                                (-2, 62, -1): "stone", (-1, 62, -1): "stone",
                                (0, 62, -1): "stone", (0, 63, -1): "stone", (-1, 65, -1): ceiling}
                world.properties[sill] = {"level": 0}
                ex, state = world.session()
                plan = plan_pool_bottom(ex, state, start, (sill,), None)
                if ceiling == "stone":
                    self.assertIsNone(plan)
                    continue
                self.assertIsNotNone(plan)

                def use_bucket(w, *, pos, item, **kwargs):
                    self.assertEqual(tuple(pos), water)
                    self.assertEqual(tuple(map(floor, w.st["pos"])), bank)
                    if item == "water_bucket":
                        self.assertEqual(_gateway_pour_target(w, water), water)
                        w.blocks.update({sill: "obsidian", water: "water"})
                        w.properties.update({sill: {}, water: {"level": 0}})
                        w.items.update(water_bucket=0, bucket=1)
                    else:
                        self.assertEqual(item, "bucket")
                        del w.blocks[water], w.properties[water]
                        w.items.update(water_bucket=1, bucket=0)
                    return {"target": pos, "changed": True}

                world.queue("move_to", *([_move] * 4))
                world.queue("interact", use_bucket, use_bucket)
                steps = drive(cast_pool_bottom(ex, state, start, plan, None), ex)
                self.assertEqual([tuple(step["pos"]) for step in steps if step["op"] == "move_to"],
                                 [tread, bank, tread, start])
                self.assertEqual(world.blocks[sill], "obsidian")
                self.assertEqual(state.count("water_bucket"), 1)
                world.assert_exhausted()

    def _script_sill_water(self, world, sills, *, then=()):
        def use_bucket(w, *, pos, item, **kwargs):
            x, y, z = p = tuple(pos)
            if item == "water_bucket":
                self.assertEqual(_gateway_pour_target(w, p), p)
                self.assertGreater(w.st["pos"][1], y)
                for sill in sills:
                    if sill[1] == y - 1 and abs(sill[0] - x) + abs(sill[2] - z) == 1:
                        w.blocks[sill] = "obsidian"
                        w.properties.pop(sill)
                w.blocks[p], w.properties[p] = "water", {"level": 0}
                w.items.update(water_bucket=0, bucket=1)
            else:
                self.assertEqual(item, "bucket")
                self.assertEqual(w.blocks.pop(p), "water")
                w.properties.pop(p)
                w.items.update(water_bucket=1, bucket=0)
            return {"target": pos, "changed": True}

        world.queue("interact", *([use_bucket] * (2 * len(sills))), *then)

    def _wall(self, **items):
        extra = {(x, 63, z): "stone" for x in range(-10, 11) for z in range(-10, 11)}
        extra.update({(x, y, z): "stone" for x in range(-1, 3) for y in range(64, 69) for z in (1, 2)})
        world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1, "iron_pickaxe": 1,
                                   "cobblestone": 16, **items}, extra=extra)
        ex, state = world.session()
        remember_underground(state)
        return world, ex, state

    def test_stone_wall_casts_before_clearing_interior_and_enters_without_full_mold(self):
        for craft_second in (False, True):
            with self.subTest(craft_second=craft_second):
                self._cast_wall_and_enter(craft_second)

    def _cast_wall_and_enter(self, craft_second):
        world, ex, state = self._wall(iron_ingot=3 if craft_second else 0)
        sources = {(3, 63, 0), *((x, 63, -7) for x in range(-5, 4))}
        world.blocks.update(dict.fromkeys(sources, "lava"))
        world.properties.update(dict.fromkeys(sources, {"level": 0}))
        world.observed = tuple(sorted(sources))
        memo_for(state).record_seen("lava_source", "lava", (3, 63, 0))
        if craft_second:
            table = (-2, 64, 0)
            world.blocks[table] = "crafting_table"
            world.observed += (table,)

            def craft(w, *, item, count, **kwargs):
                self.assertEqual((item, count), ("bucket", 1))
                w.items.update(iron_ingot=0, bucket=1)
                return {"crafted": item, "gained": {"bucket": 1}, "used": {"iron_ingot": 3}}

            world.queue("craft", craft)

        cast, cleared, fetched, stored = set(), set(), set(), []

        def dig(w, *, pos, collect, **kwargs):
            cell = tuple(pos)
            if cell in _FRAME.ring:
                self.assertEqual(w.held, "iron_pickaxe")
                self.assertFalse(collect)
                self.assertTrue(all(w.blocks[p] == "stone" for p in _FRAME.inside))
            elif cell in _FRAME.inside:
                self.assertEqual(cast, set(_FRAME.ring))
                cleared.add(cell)
            return _dig(w, pos=pos, collect=collect, **kwargs)

        def bucket(w, *, pos, item, **kwargs):
            x, y, z = p = tuple(pos)
            if item == "lava_bucket":
                self.assertIn(p, _FRAME.ring)
                self.assertNotIn(p, w.blocks)
                self.assertEqual(w.blocks[x, y, z + 1], "stone")
                self.assertTrue(all(w.blocks.get(cell) in {"stone", "obsidian", "cobblestone"}
                                    for cell in ((x, y - 1, z), (x, y - 1, z - 1),
                                                 (x - 1, y, z), (x + 1, y, z),
                                                 (x - 1, y, z - 1), (x + 1, y, z - 1), (x, y, z - 2))))
                self.assertEqual(_gateway_pour_target(w, p), p)
                old, new, block = item, "bucket", "lava"
            elif item == "water_bucket":
                lava = (x, y, z + 1)
                if lava in _FRAME.ring:
                    self.assertEqual(w.blocks[lava], "lava")
                    self.assertGreater(w.st["pos"][1], y)
                    w.blocks[lava] = "obsidian"
                    w.properties.pop(lava)
                    cast.add(lava)
                else:
                    stored.append(p)
                self.assertEqual(_gateway_pour_target(w, p), p)
                old, new, block = item, "bucket", "water"
            else:
                expected = "lava" if p in sources else "water"
                self.assertEqual(w.blocks.pop(p), expected)
                w.properties.pop(p)
                if p in sources:
                    fetched.add(p)
                old, new, block = item, expected + "_bucket", None
            if block:
                w.blocks[p], w.properties[p] = block, {"level": 0}
            w.items[old] -= 1
            w.items[new] = w.items.get(new, 0) + 1
            w.held = new
            return {"target": pos, "changed": True}

        def cross(w, *, pos, **kwargs):
            if w.blocks.get(tuple(map(floor, pos))) == "nether_portal":
                self.assertEqual(cleared, set(_FRAME.inside))
                self.assertNotIn("cobblestone", w.blocks.values())
                return _arrive()(w, pos=pos)
            return _move(w, pos=pos, **kwargs)

        world.dig = lambda pos, **kwargs: dig(world, pos=pos, **kwargs)
        world.move_to = lambda x=None, z=None, **kwargs: cross(world, x=x, z=z, **kwargs)
        world.equip = lambda item, slot="hand", **kwargs: _equip(world, item=item, slot=slot, **kwargs)
        world.place = lambda item, pos, **kwargs: _place(world, item=item, pos=pos, **kwargs)
        world.queue("interact", *([bucket] * (40 if craft_second else 60)), _activate(_FRAME))
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"}]})
        steps = drive(BuildAndEnterPortal(), ex, state, max_steps=1200)
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(fetched, sources)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("cobblestone"), 16)
        self.assertEqual(len(stored), 0 if craft_second else 10)
        self.assertEqual(state.count("bucket"), int(craft_second))
        world.assert_exhausted()

    def test_wall_backing_must_be_solid_before_any_excavation(self):
        for name in ("air", "water", "lava"):
            with self.subTest(name=name):
                world, ex, state = self._wall(lava_bucket=10)
                world.blocks[0, 67, 2] = name
                with self.assertRaises(EnvBlocked) as error:
                    drive(BuildAndEnterPortal(), ex, state)
                self.assertEqual(error.exception.missing_predicate, "safe_portal_site")
                self.assertNotIn("dig", ex.acts)

    def test_no_cast_actions_when_standing_over_lava(self):
        world = NetherWorld(items={"water_bucket": 1, "flint_and_steel": 1}, extra={(0, 63, 0): "lava"})
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", (0, 63, 0))
        with self.assertRaisesRegex(Replan, "安全站位"):
            drive(BuildAndEnterPortal(), ex, state)
        self.assertEqual(ex.acts, [])
