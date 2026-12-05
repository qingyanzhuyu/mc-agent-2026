"""Focused drive tests for observed-only side material acquisition."""
import unittest
from math import dist
from time import monotonic

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills import make
from mcagent.skills.ore_ledger import record_ore_observations
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.side_materials import GatherCoal, GatherLeather, GatherRedstone
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for


def _dry_world(items, blocks=None):
    floor = {(x, 63, z): "stone" for x in range(-2, 9) for z in range(-2, 3)}
    world = ScriptedWorld(blocks={**floor, **(blocks or {})}, items=items)
    world.st["dimension"] = "overworld"
    return world


def _cow(eid, x, **fields):
    return {"id": eid, "type": "animal", "name": "cow", "pos": [x, 64, 0.5], **fields}


def _remember_ores(state, blocks):
    record_ore_observations(state, [{"name": name, "pos": pos} for pos, name in blocks.items()])


class SideMaterialsTests(unittest.TestCase):
    def test_observed_cow_uses_dry_approach_and_collects_only_inventory_shortfall(self):
        world = _dry_world({"leather": 3})
        ex, state = world.session()
        cow = _cow(10, 6.5)
        drop = {"id": 11, "type": "item", "item": "leatherx1", "pos": [6.5, 64, 1.5]}
        self.assertTrue(GatherLeather.blocked(state))
        state.record_entity_observation(state.world_scope(), monotonic(), state.pos, 12, ("animal",), [cow])
        self.assertFalse(GatherLeather.blocked(state))

        def attack(w, *, entity_id, chase, stop_on, **_):
            self.assertEqual(entity_id, cow["id"])
            self.assertFalse(chase)
            self.assertEqual(tuple(stop_on), ("hurt", "death"))
            self.assertLessEqual(dist(w.st["pos"], cow["pos"]), 3)
            return {"hits": 3, "killed": True}

        def walk(w, *, pos, entity_id, **_):
            self.assertIsNone(entity_id)
            w.st["pos"] = list(pos)
            if list(pos) == drop["pos"]:
                w.items["leather"] += 1
            return {"pos": list(pos)}

        world.queue("get_entities", {"entities": [cow]}, {"entities": [cow]}, {"entities": [drop]})
        world.queue("attack", attack)
        world.queue("move_to", walk, walk)
        steps = drive(make("gather_leather", {"count": 4}), ex, state)
        self.assertEqual([step["op"] for step in steps], ["move_to", "attack", "move_to"])
        self.assertEqual(state.count("leather"), 4)
        self.assertTrue(GatherLeather.blocked(state))
        world.assert_exhausted()

    def test_remembered_flock_reobserves_an_adult_before_any_action(self):
        world = _dry_world({})
        ex, state = world.session()
        memo_for(state).record_landmark("cow_flock", (1, 64, 0), meta={"entity": "cow"})
        self.assertFalse(GatherLeather.blocked(state))
        cow = _cow(1, 1.5)

        def observe(w, *, types, radius):
            self.assertEqual(types, ["cow"])
            # C-1310 把共享牛群线索半径扩到 32 格，复核扫描上限随之到 40 格。
            self.assertLessEqual(radius, 40)
            self.assertEqual(ex.acts, [])
            return {"entities": [cow]}

        def attack(w, *, entity_id, chase, **_):
            self.assertEqual(entity_id, cow["id"])
            self.assertFalse(chase)
            w.items["leather"] = 1
            return {"hits": 3, "killed": True}

        world.queue("get_entities", observe, {"entities": [cow]})
        world.queue("attack", attack)
        gather = GatherLeather(count=1)
        self.assertTrue(gather.can_start(state))
        self.assertEqual([step["op"] for step in drive(gather, ex, state)], ["attack"])
        self.assertFalse(gather.can_start(state))
        self.assertEqual(state.count("leather"), 1)
        world.assert_exhausted()

    def test_remembered_cow_does_not_authorize_travel_or_attack_on_empty_adult_scan(self):
        world = _dry_world({})
        ex, state = world.session()
        memo_for(state).record_landmark("cow", (8, 64, 0))
        self.assertFalse(GatherLeather.blocked(state))
        world.queue("get_entities", {"entities": [_cow(2, 8.5, baby=True)]})
        with self.assertRaisesRegex(Replan, "成年牛"):
            drive(GatherLeather(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertTrue(GatherLeather.blocked(state))
        world.assert_exhausted()

    def test_redstone_requires_known_ore_and_iron_pick(self):
        ore = (1, 65, 0)
        for pick, known in (("stone_pickaxe", {ore: "redstone_ore"}),
                            ("iron_pickaxe", {})):
            with self.subTest(pick=pick, known=known):
                world = _dry_world({pick: 1}, {ore: "redstone_ore"})
                ex, state = world.session()
                _remember_ores(state, known)
                self.assertTrue(GatherRedstone.blocked(state))
                with self.assertRaisesRegex(Replan, "已知红石矿"):
                    drive(GatherRedstone(count=1), ex, state)
                self.assertEqual(ex.acts, [])

    def test_redstone_memo_point_beyond_twenty_blocks_stays_a_candidate(self):
        # C-1532: the memo query now reaches 48; a 21-block entry is a real supply lead.
        ore = (21, 65, 0)
        world = _dry_world({"iron_pickaxe": 1}, {})
        ex, state = world.session()
        _remember_ores(state, {ore: "redstone_ore"})
        self.assertEqual(GatherRedstone.blocked(state), "")
        self.assertTrue(GatherRedstone(count=1).can_start(state))

    def test_sealed_mine_follows_recorded_treads_to_redstone_fifteen_blocks_away(self):
        ore = (15, 25, 1)
        treads = {(x, 24, 0): None for x in range(16)}
        blocks = {(x, y, 0): "stone" for x in range(16) for y in (23, 26)}
        blocks.update({(15, y, z): "stone" for y, z in ((24, 1), (25, 2), (26, 1))})
        blocks.update({(x, 25, 1): "stone" for x in (14, 16)})
        plug = (-1, 25, 0)
        blocks.update({ore: "redstone_ore", plug: "cobblestone"})
        world = _dry_world({"iron_pickaxe": 1}, blocks)
        world.st.update(pos=[0.5, 24, 0.5], is_day=False, time_of_day=16000)
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": "mine", "scope": state.world_scope(), "dim": "overworld",
            "pos": (0, 24, 0), "cap": plug, "mine_cells": treads,
            "work_air": tuple((x, y, 0) for x, _, _ in treads for y in (24, 25)),
            "exit_plan": {"seal_cells": (plug,)}, "breach_plugs": (), "exit_pick_uses": 1,
        })
        _remember_ores(state, {ore: "redstone_ore"})
        self.assertEqual(GatherRedstone.blocked(state), "")
        self.assertTrue(GatherCoal.blocked(state))
        rules = RulePlanner(target_goal="crafters_crafting_crafters")
        decision = rules._choose_mine_supply(state, state.get_sealed_shelter())
        self.assertIsNotNone(decision)
        self.assertEqual(decision.skill.name, "gather_redstone")
        self.assertEqual(decision.goal_work_for, "crafters_crafting_crafters")

        def dig(w, *, pos, collect, **kwargs):
            self.assertEqual(tuple(pos), ore)
            self.assertTrue(collect)
            w.items["redstone"] = 4
            return {"dug": w.blocks.pop(ore), "gained": {"redstone": 4}}

        # Opening this ore into unknown air would break the recorded enclosure.
        outer = (15, 25, 2)
        del world.blocks[outer]
        with self.assertRaisesRegex(Replan, "安全补齐"):
            drive(GatherRedstone(count=1), ex, state)
        self.assertIn(ore, world.blocks)
        self.assertEqual(state.pos, [0.5, 24, 0.5])
        world.blocks[outer] = "stone"
        world.invalidate_block_cache(outer)
        world.queue("dig", dig)
        drive(GatherRedstone(count=1), ex, state)
        self.assertEqual(state.count("redstone"), 4)
        self.assertEqual(state.pos, [0.5, 24, 0.5])
        self.assertEqual(world.blocks[plug], "cobblestone")
        world.assert_exhausted()

    def test_sealed_mine_tunnel_reaches_redstone_thirty_blocks_away(self):
        # C-1532: the memo point is 30 blocks down the level, well outside the old 20-block
        # sweep. Each dispatch cuts a bounded enclosed batch; the next one resumes from the
        # newly recorded tread until the ore is within eye reach.
        plug, ore = (-1, 25, 0), (0, 25, 30)
        blocks = {(x, y, z): "stone" for x in (-2, -1, 0, 1, 2)
                  for y in range(22, 28) for z in range(-2, 32)}
        blocks[(0, 24, 0)] = blocks[(0, 25, 0)] = "air"
        blocks[ore] = "redstone_ore"
        blocks[plug] = "cobblestone"
        world = _dry_world({"iron_pickaxe": 1}, blocks)
        world.st.update(pos=[0.5, 24.0, 0.5], is_day=True)
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": "mine", "scope": state.world_scope(), "dim": "overworld",
            "pos": (0, 24, 0), "cap": plug, "mine_cells": {(0, 24, 0): None},
            "work_air": ((0, 24, 0), (0, 25, 0)),
            "exit_plan": {"seal_cells": (plug,)}, "breach_plugs": (), "exit_pick_uses": 1,
        })
        _remember_ores(state, {ore: "redstone_ore"})
        self.assertEqual(GatherRedstone.blocked(state), "")

        def dig(pos, collect=True, **kwargs):
            cell = tuple(pos)
            name = world.blocks.pop(cell, "air")
            world.calls.append(("dig", {"pos": list(pos), "collect": collect}))
            if name in ("redstone_ore", "deepslate_redstone_ore") and collect:
                world.items["redstone"] = world.items.get("redstone", 0) + 4
                return {"dug": name, "gained": {"redstone": 4}}
            return {"dug": name}

        world.dig = dig
        gather = GatherRedstone(count=4)
        for _ in range(6):
            drive(gather, ex, state)
            if state.count("redstone") >= 4:
                break
        self.assertEqual(state.count("redstone"), 4)
        self.assertEqual(state.pos[1], 24.0)
        self.assertTrue(any(cell[2] >= 29 for cell in state.get_sealed_shelter()["mine_cells"]))
        self.assertEqual(world.blocks[plug], "cobblestone")

    def test_redstone_repeats_safe_cuts_only_until_stock_target(self):
        blocks = {(-1, 65, 0): "deepslate_redstone_ore", (0, 65, 1): "redstone_ore", (1, 65, 0): "redstone_ore"}
        world = _dry_world({"iron_pickaxe": 1, "redstone": 4}, blocks)
        ex, state = world.session()
        _remember_ores(state, blocks)
        self.assertFalse(GatherRedstone.blocked(state))

        def dig(w, *, pos, collect, stop_on):
            self.assertTrue(collect)
            self.assertEqual(tuple(stop_on), ("hurt", "death"))
            w.items["redstone"] += 4
            return {"dug": w.blocks.pop(tuple(pos)), "gained": {"redstone": 4}}

        world.queue("dig", dig, dig)
        steps = drive(make("gather_redstone", {"count": 12}), ex, state)
        cuts = [step for step in steps if step["op"] == "dig"]
        self.assertEqual([step["item"] for step in cuts], ["deepslate_redstone_ore", "redstone_ore"])
        self.assertEqual(state.count("redstone"), 12)
        self.assertTrue(GatherRedstone.blocked(state))
        self.assertEqual(world.blocks[(1, 65, 0)], "redstone_ore")
        world.assert_exhausted()

    def test_redstone_does_not_mine_liquid_adjacent_ore(self):
        ore = (1, 65, 0)
        blocks = {ore: "redstone_ore"}
        world = _dry_world({"iron_pickaxe": 1}, {**blocks, (1, 65, 1): "water"})
        ex, state = world.session()
        _remember_ores(state, blocks)
        with self.assertRaisesRegex(Replan, "安全补齐"):
            drive(GatherRedstone(count=1), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.blocks[ore], "redstone_ore")

    def test_coal_uses_short_dry_route_and_returns_after_one_drop(self):
        ore = (3, 64, 0)
        blocks = {ore: "coal_ore", (4, 64, 0): "coal_ore"}
        world = _dry_world({"wooden_pickaxe": 1}, blocks)
        ex, state = world.session()
        initial = world.st["pos"][:]
        _remember_ores(state, blocks)
        self.assertFalse(GatherCoal.blocked(state))

        def dig(w, *, pos, collect, **_):
            self.assertEqual(tuple(pos), ore)
            self.assertTrue(collect)
            self.assertLessEqual(dist(w.st["pos"], (3.5, 64, 0.5)), 1)
            w.items["coal"] = 1
            return {"dug": w.blocks.pop(tuple(pos)), "gained": {"coal": 1}}

        world.queue("dig", dig)
        steps = drive(make("gather_coal"), ex, state)
        self.assertIn("ore_sweep_step", [step.get("reason") for step in steps])
        self.assertEqual(steps[-1]["reason"], "ore_sweep_return")
        self.assertEqual(world.st["pos"], initial)
        self.assertEqual(state.count("coal"), 1)
        self.assertFalse(GatherCoal().can_start(state))
        self.assertTrue(GatherCoal(count=2).can_start(state))
        world.assert_exhausted()

    def test_copper_prep_preserves_storage_blocks_and_picks_up_ore_drops(self):
        ore, storage = (1, 65, 0), (-1, 65, 0)
        blocks = {ore: "deepslate_copper_ore", storage: "raw_copper_block"}
        world = _dry_world({"stone_pickaxe": 1}, blocks)
        ex, state = world.session()
        _remember_ores(state, blocks)

        def dig(w, *, pos, collect, **_):
            self.assertEqual(tuple(pos), ore)
            self.assertTrue(collect)
            w.items["raw_copper"] = 2
            return {"dug": w.blocks.pop(tuple(pos)), "gained": {"raw_copper": 2}}

        world.queue("dig", dig)
        drive(make("gather_raw_copper"), ex, state)
        self.assertEqual(state.count("raw_copper"), 2)
        self.assertEqual(world.blocks[storage], "raw_copper_block")
        world.assert_exhausted()
