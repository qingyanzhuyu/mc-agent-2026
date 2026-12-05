"""P6 附魔契约。每次界面变化由该用例显式安排。"""
from __future__ import annotations

import unittest
from math import dist
from time import monotonic

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.enchant import EnchantItem, GatherEnchantBookMaterial, _option, enchant_book_material_evidence
from mcagent.skills.enchant_lapis import GatherEnchantLapis
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for


_STATION = (2, 64, 0)
_TABLE = (0, 64, 2)
_ITEM = "iron_pickaxe"
_ADV = "minecraft:story/enchant_item"
_ENCHANTMENTS = [{"name": "efficiency", "level": 1}]


def _entry(name, count=1, **extra):
    return {"name": name, "count": count, **extra}


def _options():
    return [
        {"index": 0, "level_required": 13, "lapis_cost": 1, "hint": {"enchantment": "efficiency", "level": 2}, "available": False},
        {"index": 1, "level_required": 5, "lapis_cost": 2, "hint": {"enchantment": "efficiency", "level": 1}, "available": True},
        {"index": 2, "level_required": 8, "lapis_cost": 3, "hint": {"enchantment": "unbreaking", "level": 2}, "available": False},
    ]


def _view(item=None, lapis=0, options=(), *, window="enchantment"):
    return {
        "window": window,
        "target": "enchanting_table",
        "sections": {
            "item": [] if item is None else [item],
            "lapis": [_entry("lapis_lazuli", lapis)] if lapis else [],
        },
        "options": list(options),
    }


def _find(*matches):
    return {"blocks": [{"name": name, "pos": list(pos)} for name, pos in matches]}


def _progress(done=False):
    return {"ready": True, "advancements": [{"id": _ADV, "status": "completed"}] if done else []}


class EnchantWorld(ScriptedWorld):
    def __init__(self, *, items=None, at_table=True, xp=6, empty_slots=None):
        ground = {(x, 63, z): "stone" for x in range(-2, 4) for z in range(-2, 4)}
        if at_table:
            ground[_STATION] = "enchanting_table"
        super().__init__(blocks=ground, items={_ITEM: 1, "lapis_lazuli": 2} if items is None else items)
        self.st.update(dimension="overworld", xp_level=xp)
        self.pick_uses = {}
        self.enchanted = set()
        self.empty_slots = empty_slots

    def make_narrow_shelter(self):
        self.blocks.update({(x, y, z): "dirt" for x in range(-2, 3) for y in range(63, 67) for z in range(-2, 3)})
        for cell in ((0, 64, 0), (0, 65, 0), (1, 64, 0), (1, 65, 0)):
            del self.blocks[cell]
        self.blocks[-1, 64, 0] = "bedrock"
        self.st["is_day"] = False

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if self.empty_slots is not None:
            inv["empty_slots"] = self.empty_slots
        for row in inv["items"]:
            if (uses := self.pick_uses.get(row["name"])) is not None:
                row["durability"] = [uses, 1561]
            if row["name"] in self.enchanted:
                row["enchantments"] = _ENCHANTMENTS
        return inv


class LapisMineWorld(EnchantWorld):
    """Sealed mine corridor: stone floor, no station, and one scripted lapis break."""

    def __init__(self):
        super().__init__(items={"stone_pickaxe": 1, "bread": 8}, at_table=False, xp=0)
        self.blocks.update({(x, 63, z): "stone" for x in range(-2, 22) for z in range(-2, 3)})

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        raise AssertionError("memo ore candidates must not trigger a fresh scan")

    def dig(self, pos, collect=True, *, stop_on=None):
        cell = tuple(pos)
        self.blocks.pop(cell, None)
        self.items["lapis_lazuli"] = self.items.get("lapis_lazuli", 0) + 1
        return {"dug": "lapis_ore", "gained": {"lapis_lazuli": 1}, "tool": "stone_pickaxe"}


def _arrange_exchange(world, *, item=_ITEM, enchanted=True, first_slot_available=True):
    result = "enchanted_book" if item == "book" else item

    def act_success(lapis_cost, option_idx):
        def respond(world, *, ops, **request):
            self._check = ops
            assert ops == [
                {"op": "put", "item": item, "count": 1, "to": "item"},
                {"op": "put", "item": "lapis_lazuli", "count": lapis_cost, "to": "lapis"},
                {"op": "select", "option": option_idx},
                {"op": "take", "from": "item"},
            ]
            if enchanted:
                world.items[item] -= 1
                world.items["lapis_lazuli"] -= lapis_cost
                world.items[result] = world.items.get(result, 0) + 1
                world.enchanted.add(result)
            return {
                "done": [
                    {"op": "put", "put": item, "count": 1, "to": "item"},
                    {"op": "put", "put": "lapis_lazuli", "count": lapis_cost, "to": "lapis"},
                    {"op": "select", "option": option_idx},
                    {"op": "take", "took": {result: 1}, "from": "item"},
                ],
                "window": _view(),
            }
        return respond

    self = type("_Holder", (), {})()
    world.queue("window_view", _view())
    if not first_slot_available:
        err_view = _view(_entry(item), lapis=1, options=_options())
        world.queue("window_act", ApiError(
            "option_unavailable",
            "option 0 requires level 13",
            {
                "failed_op": 2,
                "done": [
                    {"op": "put", "put": item, "count": 1, "to": "item"},
                    {"op": "put", "put": "lapis_lazuli", "count": 1, "to": "lapis"},
                ],
                "window": err_view,
            },
        ))
        world.queue("window_view", _view())
        world.queue("window_act", act_success(2, 1))
    else:
        world.queue("window_act", act_success(1, 0))
    if enchanted:
        world.queue("advancements", _progress(True))


def _arrange_table_crafts(test, world, *products):
    recipes = {
        "paper": ({"sugar_cane": 3}, 3),
        "book": ({"paper": 3, "leather": 1}, 1),
        "enchanting_table": ({"book": 1, "diamond": 2, "obsidian": 4}, 1),
    }

    def for_product(product):
        def craft(w, *, item, count, **_):
            test.assertEqual((item, count), (product, 1))
            reagents, output = recipes[product]
            for material, units in reagents.items():
                test.assertGreaterEqual(w.items.get(material, 0), units, material)
                w.items[material] -= units
            w.items[item] = w.items.get(item, 0) + output
            return {"crafted": item, "gained": output}
        return craft

    world.queue("craft", *(for_product(product) for product in products))


class EnchantPlanningTests(unittest.TestCase):
    def test_enchant_dispatches_four_obsidian_without_portal_progress(self):
        world = EnchantWorld(items={"diamond": 2, "diamond_pickaxe": 1, "lapis_lazuli": 1}, at_table=False, xp=2)
        world.pick_uses["diamond_pickaxe"] = 600
        _, state = world.session()
        goal = GOAL_MAP["enchant_item"]
        self.assertEqual(goal.active_prereqs(state), ())
        rules = RulePlanner(target_goal=goal.id)

        skill, reason = rules.expand_objective_skill(state)

        self.assertIsNotNone(skill, reason)
        self.assertEqual((skill.name, skill.args["count"]), ("mine_obsidian", 4))

    def test_funded_enchant_outranks_preparing_a_diamond_pickaxe(self):
        world = EnchantWorld(items={
            "diamond": 3, "obsidian": 4, "book": 1, "lapis_lazuli": 1,
            "iron_pickaxe": 1, "stick": 2, "crafting_table": 1,
            "shield": 1, "bread": 8, "bucket": 1, "water_bucket": 1,
        }, at_table=False, xp=2)
        world.pick_uses["iron_pickaxe"] = 200
        world.st.update(is_day=True, time_of_day=6000)
        _, state = world.session()
        completed = {"minecraft:story/mine_diamond", "minecraft:story/shiny_gear"}
        ledger = tuple(GOAL_MAP[gid] for gid in ("mine_diamond", "prep_diamond_pickaxe", "enchant_item"))

        for armor in (0, 6):
            with self.subTest(armor=armor):
                state.set_status({**state.st, "armor_points": armor})
                ranked = rank_actionable_goals(state, ledger, completed_advs=completed)
                self.assertEqual([step.step_goal.id for step in ranked], ["enchant_item", "prep_diamond_pickaxe"])
                rules = RulePlanner(ledger=ledger)
                rules.completed_advancements.update(completed)
                decision = rules.choose(state)
                self.assertIsInstance(decision.skill, EnchantItem, decision.reason)

    def test_table_supply_does_not_rank_without_lapis_or_a_way_to_gain_xp(self):
        for lapis, xp, ore, expected in (
            (0, 2, None, False), (1, 0, None, False), (1, 0, "iron_ore", False),
            (1, 0, "deepslate_lapis_ore", True),
        ):
            with self.subTest(lapis=lapis, xp=xp, ore=ore):
                world = EnchantWorld(items={"diamond": 2, "diamond_pickaxe": 1, "lapis_lazuli": lapis},
                                     at_table=False, xp=xp)
                world.pick_uses["diamond_pickaxe"] = 600
                _, state = world.session()
                if ore:
                    memo_for(state).record_seen(ore.removeprefix("deepslate_"), ore, (2, 64, 0))
                goal = GOAL_MAP["enchant_item"]
                self.assertEqual(bool(rank_actionable_goals(state, (goal,))), expected)

    def test_missing_lapis_dispatches_memo_ore_before_building_the_station(self):
        ore = (1, 64, 0)
        world = EnchantWorld(items={"diamond_pickaxe": 1, "diamond": 2, "book": 1}, at_table=False, xp=2)
        world.pick_uses["diamond_pickaxe"] = 600
        world.blocks[ore] = "deepslate_lapis_ore"
        ex, state = world.session()
        memo_for(state).record_seen("lapis_ore", "deepslate_lapis_ore", ore)
        rules = RulePlanner(ledger=(GOAL_MAP["enchant_item"],))

        def cut(w, *, pos, collect, **_):
            self.assertEqual((tuple(pos), collect), (ore, True))
            w.items["lapis_lazuli"] = 4
            return {"dug": w.blocks.pop(ore), "gained": {"lapis_lazuli": 4}}

        world.queue("dig", cut)
        skill, reason = rules.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        drive(skill, ex, state)
        self.assertEqual(state.count("lapis_lazuli"), 4)
        skill, reason = rules.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual((skill.name, skill.args["count"]), ("mine_obsidian", 4))

    def test_missing_lapis_ore_does_not_open_a_blind_or_pre_diamond_chain(self):
        goal = GOAL_MAP["enchant_item"]
        for items, xp, distance in (
            ({"diamond_pickaxe": 1}, 0, 1),
            ({"iron_pickaxe": 1}, 2, 1),
            ({"diamond": 2}, 2, 1),
            ({"diamond_pickaxe": 1}, 2, 20),
        ):
            with self.subTest(items=items, xp=xp, distance=distance):
                _, state = EnchantWorld(items=items, at_table=False, xp=xp).session()
                memo_for(state).record_seen("lapis_ore", "lapis_ore", (distance, 64, 0))
                self.assertFalse(rank_actionable_goals(state, (goal,)))

    def test_ranked_enchant_retrieves_known_boxed_lapis_even_with_a_table(self):
        items = {"diamond_pickaxe": 1, "enchanting_table": 1}
        _, state = EnchantWorld(items=items, at_table=False, xp=2).session()
        memo = memo_for(state)
        chest = (2, 64, 0)
        memo.record_chest(chest, role="camp", items={"lapis_lazuli": 2})
        rules = RulePlanner(ledger=(GOAL_MAP["enchant_item"],))
        skill, reason = rules.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual((skill.name, skill.args["mode"], skill.args["item"], skill.args["count"]),
                         ("manage_camp_chest", "withdraw", "lapis_lazuli", 1))
        memo.invalidate_chest(chest, reason="missing_block")
        self.assertIsNone(rules.expand_objective_skill(state)[0])


class EnchantTests(unittest.TestCase):
    def test_carves_shelter_worksite_without_touching_sealed_exit(self):
        world = EnchantWorld(items={_ITEM: 1, "lapis_lazuli": 2, "enchanting_table": 1}, at_table=False)
        world.make_narrow_shelter()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find())
        _arrange_exchange(world)
        ex, state = world.session()
        seal = (0, 64, 1)
        state.set_sealed_shelter({"pos": (0, 64, 0), "kind": "alcove", "cap": list(seal), "exit_cells": (seal,)})

        steps = drive(EnchantItem(), ex, state)

        self.assertTrue(next(step for step in steps if step["op"] == "enchantment_evidence")["advancement_confirmed"])
        first_two_digs = [tuple(args["pos"]) for method, args in world.calls if method == "dig"][:2]
        self.assertEqual(first_two_digs, [(0, 65, -1), (0, 64, -1)])
        self.assertEqual([tuple(args["pos"]) for method, args in world.calls if method == "place"], [(0, 64, -1)])
        self.assertEqual(world.blocks[seal], "dirt")
        self.assertNotIn((1, 64, 0), world.blocks)
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        world.assert_exhausted()

    def test_no_dry_worksite_after_crafting_hangs_with_table_in_bag(self):
        world = EnchantWorld(items={_ITEM: 1, "lapis_lazuli": 2, "book": 1, "diamond": 2, "obsidian": 4},
                             at_table=False)
        world.blocks[_TABLE] = "crafting_table"
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(("crafting_table", _TABLE)))

        def craft_then_block_site(w, **_):
            w.make_narrow_shelter()
            w.blocks[_TABLE] = "water"
            w.blocks[0, 66, -1] = "gravel"
            w.invalidate_block_cache(full=True)
            w.items.update(book=0, diamond=0, obsidian=0, enchanting_table=1)
            return {"crafted": "enchanting_table", "gained": 1}

        world.queue("craft", craft_then_block_site)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(EnchantItem(), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "placement_sites:2")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("enchanting_table"), 1)
        world.assert_exhausted()

    def test_single_batch_enchantment_succeeds_on_first_act(self):
        world = EnchantWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("enchanting_table", _STATION)))
        _arrange_exchange(world, first_slot_available=True)
        ex, state = world.session()
        steps = drive(EnchantItem(), ex, state)
        self.assertEqual(ex.acts, ["window/view", "window/act"])
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(steps[-1]["option"], 0)
        self.assertEqual(steps[-1]["quoted_lapis"], 1)
        self.assertEqual(state.count("lapis_lazuli"), 1)
        world.assert_exhausted()

    def test_reuse_selects_affordable_option_and_confirms_bag(self):
        world = EnchantWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("enchanting_table", _STATION)))
        _arrange_exchange(world, first_slot_available=False)
        ex, state = world.session()
        steps = drive(EnchantItem(), ex, state)
        batches = [call["ops"] for method, call in world.calls if method == "window_act"]
        self.assertEqual(batches[-1], [
            {"op": "put", "item": _ITEM, "count": 1, "to": "item"},
            {"op": "put", "item": "lapis_lazuli", "count": 2, "to": "lapis"},
            {"op": "select", "option": 1},
            {"op": "take", "from": "item"},
        ])
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(state.count(_ITEM), 1)
        world.assert_exhausted()

    def test_fetches_only_enchantment_book_when_a_known_table_is_placed(self):
        world = EnchantWorld(items={"lapis_lazuli": 1}, xp=2)
        shelf = (0, 64, 5)
        world.blocks[shelf] = "bookshelf"
        world.blocks.update({(x, 63, z): "stone" for x in (0, 1) for z in (4, 5, 6)})
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(("bookshelf", shelf)))

        def cut(w, *, pos, collect, **_):
            self.assertEqual(tuple(pos), shelf)
            self.assertTrue(collect)
            w.items["book"] = 1
            return {"dug": w.blocks.pop(shelf), "gained": {"book": 1}}

        world.queue("dig", cut)
        _arrange_exchange(world, item="book")
        ex, state = world.session()
        memo_for(state).record_station("enchanting_table", _STATION)
        goal = GOAL_MAP["enchant_item"]
        self.assertEqual(goal.active_prereqs(state), ())
        skill, reason = RulePlanner(target_goal=goal.id).expand_objective_skill(state)
        self.assertIsInstance(skill, EnchantItem, reason)

        steps = drive(skill, ex, state)

        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(state.count("enchanted_book"), 1)
        self.assertNotIn("craft", ex.acts)
        self.assertNotIn("place", ex.acts)
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        self.assertTrue(all(call["target"] == {"pos": list(_STATION)} for method, call in world.calls
                            if method in ("window_view", "window_act")))
        world.assert_exhausted()

    def test_crafts_and_places_table_and_can_return_enchanted_book(self):
        world = EnchantWorld(items={"book": 2, "diamond": 2, "obsidian": 4, "lapis_lazuli": 2}, at_table=False)
        world.blocks[_TABLE] = "crafting_table"
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(("crafting_table", _TABLE)))

        def craft(world, item, count, **kwargs):
            self.assertEqual((item, count), ("enchanting_table", 1))
            for reagent, units in (("book", 1), ("diamond", 2), ("obsidian", 4)):
                world.items[reagent] -= units
            world.items[item] = 1
            return {"crafted": item, "gained": 1}

        world.queue("craft", craft)
        _arrange_exchange(world, item="book")
        ex, state = world.session()
        drive(EnchantItem(), ex, state)
        self.assertEqual(ex.acts[:2], ["craft", "place"])
        self.assertEqual(state.count("enchanted_book"), 1)
        world.assert_exhausted()

    def test_cane_and_leather_supply_table_and_enchant_input(self):
        for gear in (True, False):
            with self.subTest(gear=gear):
                books = 1 if gear else 2
                pick = "diamond_pickaxe"
                world = EnchantWorld(items={
                    "sugar_cane": 3 * books, "leather": books, "diamond": 2, "obsidian": 4,
                    "lapis_lazuli": 1, **({pick: 1} if gear else {}),
                }, at_table=False, xp=1)
                world.blocks[_TABLE] = "crafting_table"
                world.queue("advancements", _progress())
                world.queue("find_blocks", _find(), *[_find(("crafting_table", _TABLE))] * (books + 1))

                products = ("paper", "book", "enchanting_table")
                _arrange_table_crafts(self, world, *products, *(("paper", "book") if not gear else ()))
                _arrange_exchange(world, item=pick if gear else "book")
                ex, state = world.session()
                steps = drive(EnchantItem(), ex, state)
                evidence = next(step for step in steps if step["op"] == "enchantment_evidence")
                self.assertTrue(evidence["advancement_confirmed"])
                self.assertEqual(evidence["item"], pick if gear else "enchanted_book")
                self.assertEqual(state.count("lapis_lazuli"), 0)
                self.assertEqual(state.count("book"), 0)
                if gear:
                    self.assertEqual(steps[-1]["reason"], "reclaim_station")
                    self.assertEqual(state.count("enchanting_table"), 1)
                world.assert_exhausted()

    def test_observed_cow_and_cane_supply_one_enchant_without_exploring(self):
        gear = "diamond_pickaxe"
        world = EnchantWorld(items={gear: 1, "diamond": 2, "obsidian": 4, "lapis_lazuli": 1},
                             at_table=False, xp=1)
        world.blocks.update({(x, 63, z): "stone" for x in range(4, 13) for z in range(-2, 4)})
        cow = {"id": 8, "name": "cow", "type": "passive", "pos": [7.5, 64, 0.5]}
        drop = {"id": 9, "type": "item", "item": "leatherx1", "pos": [7.5, 64, 1.5]}
        stalk = [(9, y, 0) for y in range(64, 68)]
        world.blocks.update(dict.fromkeys(stalk, "sugar_cane"))
        table = (7, 64, 3)
        world.blocks[table] = "crafting_table"
        ex, state = world.session()
        gather = GatherEnchantBookMaterial()
        self.assertFalse(gather.can_start(state))
        self.assertEqual(enchant_book_material_evidence(state), ())
        state.record_entity_observation(state.world_scope(), monotonic(), state.pos, 12, ("cow",), [cow])
        memo_for(state).record_landmark("sugar_cane", stalk[0], dimension="overworld")
        self.assertCountEqual(enchant_book_material_evidence(state), ("leather", "sugar_cane"))
        self.assertTrue(gather.can_start(state))

        def attack(w, *, entity_id, chase, stop_on, **_):
            self.assertEqual(entity_id, cow["id"])
            self.assertFalse(chase)
            self.assertEqual(tuple(stop_on), ("hurt", "death"))
            self.assertLessEqual(dist(w.st["pos"], cow["pos"]), 3)
            return {"hits": 3, "killed": True}

        def pickup_leather(w, *, pos, **_):
            self.assertEqual(list(pos), drop["pos"])
            w.st["pos"] = list(pos)
            w.items["leather"] = 1
            return {"pos": w.st["pos"]}

        def move_to_cow(w, *, pos, entity_id, **_):
            self.assertIsNone(entity_id, "approach the verified location, not an unchecked live-follow")
            self.assertLessEqual(dist(pos, cow["pos"]), 3)
            w.st["pos"] = list(pos)
            return {"pos": w.st["pos"]}

        def cut(w, *, pos, collect, **_):
            self.assertFalse(collect)
            self.assertEqual(w.blocks.pop(tuple(pos)), "sugar_cane")
            w.items["sugar_cane"] = w.items.get("sugar_cane", 0) + 1
            return {"dug": "sugar_cane"}

        def reclaim(w, *, pos, **_):
            self.assertEqual(w.blocks.pop(tuple(pos)), "enchanting_table")
            w.items["enchanting_table"] = 1
            return {"dug": "enchanting_table", "gained": {"enchanting_table": 1}}

        world.queue("get_entities", {"entities": [cow]}, {"entities": [cow]}, {"entities": [drop]},
                    {"entities": []}, {"entities": []})
        world.queue("move_to", move_to_cow, pickup_leather)
        world.queue("attack", attack)
        world.queue("dig", cut, cut, cut, reclaim)
        world.queue("find_blocks", _find(*[("sugar_cane", pos) for pos in stalk]),
                    _find(), _find(("crafting_table", table)), _find(("crafting_table", table)))
        world.queue("advancements", _progress())
        _arrange_table_crafts(self, world, "paper", "book", "enchanting_table")
        _arrange_exchange(world, item=gear)

        drive(gather, ex, state)
        self.assertEqual((state.count("leather"), state.count("sugar_cane")), (1, 3))
        self.assertEqual(world.blocks[stalk[0]], "sugar_cane")
        self.assertFalse(gather.can_start(state))
        self.assertNotIn("craft", ex.acts)
        steps = drive(EnchantItem(), ex, state)
        self.assertTrue(next(step for step in steps if step["op"] == "enchantment_evidence")["advancement_confirmed"])
        self.assertEqual(tuple(state.count(item) for item in ("leather", "sugar_cane", "diamond", "obsidian", "lapis_lazuli")),
                         (0, 0, 0, 0, 0))
        self.assertEqual(ex.acts.count("window/act"), 1)
        world.assert_exhausted()

    def test_memoized_cane_can_be_gathered_without_leather(self):
        world = EnchantWorld(items={_ITEM: 1, "sugar_cane": 2}, at_table=False)
        pos = (2, 65, 1)
        world.blocks[pos] = "sugar_cane"
        ex, state = world.session()
        memo_for(state).record_landmark("sugar_cane", pos, dimension="overworld")
        self.assertEqual(enchant_book_material_evidence(state), ("sugar_cane",))
        world.queue("find_blocks", _find(("sugar_cane", pos)))

        def cut(w, *, pos, collect, **_):
            self.assertFalse(collect)
            w.items["sugar_cane"] += 1
            return {"dug": w.blocks.pop(tuple(pos))}

        world.queue("dig", cut)
        drive(GatherEnchantBookMaterial(), ex, state)
        self.assertEqual(state.count("sugar_cane"), 3)
        self.assertEqual(ex.acts, ["dig"])
        world.assert_exhausted()

    def test_vanished_cow_does_not_authorize_a_blind_chase(self):
        world = EnchantWorld(items={_ITEM: 1, "paper": 3}, at_table=False)
        ex, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), [
            {"id": 8, "name": "cow", "type": "passive", "pos": [7.5, 64, 0.5]},
        ])
        self.assertEqual(enchant_book_material_evidence(state), ("leather",))
        world.queue("get_entities", {"entities": [
            {"id": 9, "name": "cow", "type": "passive", "pos": [2.5, 64, 0.5], "baby": True},
        ]})
        with self.assertRaises(EnvBlocked):
            drive(GatherEnchantBookMaterial(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(enchant_book_material_evidence(state), ())
        world.assert_exhausted()

    def test_harvests_cane_from_dry_shore_and_enchants_with_crafted_table(self):
        cane, table = (20, 64, 0), (19, 64, 2)
        stalk = [(20, y, 0) for y in range(64, 68)]
        world = EnchantWorld(items={
            "leather": 1, "diamond": 2, "obsidian": 4, "lapis_lazuli": 1, "diamond_pickaxe": 1,
        }, at_table=False, xp=1)
        world.blocks.update({(x, 63, z): "stone" for x in range(24) for z in range(-1, 4)})
        world.blocks.update(dict.fromkeys(stalk, "sugar_cane"))
        world.blocks.update({
            (20, 63, 0): "dirt", (21, 63, 0): "water", (21, 64, 0): "water", (20, 64, -1): "water",
            table: "crafting_table",
        })
        world.queue("advancements", _progress())

        def find_cane(w, *, types, radius, **_):
            if "sugar_cane" not in types:
                return _find()
            return _find(*[("sugar_cane", pos) for pos in stalk if dist(w.st["pos"], pos) <= radius])

        world.queue("find_blocks", _find(), _find(), find_cane,
                    _find(("crafting_table", table)), _find(("crafting_table", table)))
        dry_drop = (19.5, 64.0, 1.5)
        wet_drop = (20.5, 64.0, -0.5)

        def cut(w, *, pos, collect, **_):
            self.assertFalse(collect, "automatic collection can chase a drop into water")
            self.assertEqual(w.blocks.pop(tuple(pos)), "sugar_cane")
            return {"dug": "sugar_cane", "gained": {}}

        def pickup(w, *, pos, **_):
            self.assertEqual(tuple(pos), dry_drop)
            w.st["pos"] = list(pos)
            w.items["sugar_cane"] = w.items.get("sugar_cane", 0) + 1
            return {"pos": w.st["pos"]}

        def reach_shore(w, *, pos, **_):
            x, y, z = map(int, pos)
            self.assertEqual(w.blocks[x, y - 1, z], "stone")
            self.assertNotIn(w.blocks.get((x, y, z)), ("water", "sugar_cane"))
            w.st["pos"] = list(pos)
            return {"pos": w.st["pos"]}

        def reclaim(w, *, pos, **_):
            self.assertEqual(w.blocks.pop(tuple(pos)), "enchanting_table")
            w.items["enchanting_table"] = 1
            return {"dug": "enchanting_table", "gained": {"enchanting_table": 1}}

        world.queue("move_to", reach_shore, pickup, pickup, pickup)
        world.queue("dig", cut, cut, cut, reclaim)
        drops = {"entities": [
            {"id": i, "type": "item", "item": "sugar_canex1", "pos": pos}
            for i, pos in enumerate((wet_drop, dry_drop), 1)
        ]}
        world.queue("get_entities", drops, drops, drops)
        _arrange_table_crafts(self, world, "paper", "book", "enchanting_table")
        _arrange_exchange(world, item="diamond_pickaxe")
        ex, state = world.session()

        steps = drive(EnchantItem(), ex, state)

        self.assertTrue(next(step for step in steps if step["op"] == "enchantment_evidence")["advancement_confirmed"])
        self.assertEqual([tuple(call["pos"]) for method, call in world.calls if method == "dig"][:3],
                         list(reversed(stalk[1:])))
        self.assertEqual(world.blocks[cane], "sugar_cane")
        self.assertEqual(state.count("leather"), 0)
        self.assertEqual(state.count("lapis_lazuli"), 0)
        world.assert_exhausted()

    def test_village_books_supply_table_and_enchant_input_without_leather(self):
        village, shelf, table = (60, 64, 0), (62, 64, 0), (60, 64, 2)
        for anchor, cooling in ((village, False), (village, True), ((100, 64, 0), False)):
            with self.subTest(anchor=anchor, cooling=cooling):
                world = EnchantWorld(items={"diamond": 2, "obsidian": 4, "lapis_lazuli": 1}, at_table=False, xp=1)
                world.blocks.update({(x, 63, z): "stone" for x in range(65) for z in range(-2, 4)})
                world.blocks.update({shelf: "bookshelf", table: "crafting_table"})
                world.queue("advancements", _progress())
                world.queue("find_blocks", _find(), _find())
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("village", anchor)
                if cooling:
                    memo.mark_unreachable(anchor, category="landmark", error_code="path_not_found", cooldown_s=120)
                if cooling or anchor != village:
                    with self.assertRaises(EnvBlocked):
                        drive(EnchantItem(), ex, state)
                    self.assertNotIn("move_to", ex.acts)
                    self.assertIn(shelf, world.blocks)
                    world.assert_exhausted()
                    continue

                world.queue("find_blocks", _find(("bookshelf", shelf)), _find(("crafting_table", table)))

                def cut(w, *, pos, collect, **_):
                    self.assertEqual(tuple(pos), shelf)
                    self.assertTrue(collect)
                    self.assertLess(abs(w.st["pos"][0] - shelf[0]), 4)
                    w.blocks.pop(shelf)
                    w.items["book"] = 3
                    return {"dug": "bookshelf", "gained": {"book": 3}}

                world.queue("dig", cut)
                _arrange_table_crafts(self, world, "enchanting_table")
                _arrange_exchange(world, item="book")

                decision = CampaignPlanner(mode="focus", focus_skill="enchant_item").select(state, [])
                self.assertIsInstance(decision.skill, EnchantItem, decision.reason)
                steps = drive(decision.skill, ex, state)

                self.assertTrue(next(step for step in steps if step["op"] == "enchantment_evidence")["advancement_confirmed"])
                self.assertNotIn(shelf, world.blocks)
                self.assertEqual(state.count("enchanted_book"), 1)
                world.assert_exhausted()

    def test_missing_lapis_or_experience_replans_before_touching_window(self):
        for items, xp, message in [({_ITEM: 1}, 6, "青金石"), ({_ITEM: 1, "lapis_lazuli": 2}, 0, "经验")]:
            with self.subTest(message=message):
                world = EnchantWorld(items=items, xp=xp)
                world.queue("advancements", _progress())
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, message):
                    drive(EnchantItem(), ex, state)
                self.assertEqual(ex.acts, [])

    def test_no_station_or_materials_exposes_search_fields(self):
        world = EnchantWorld(at_table=False)
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find())
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(EnchantItem(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "station_ready:enchanting_table")
        self.assertIn("半径 8 格", caught.exception.searched_volume)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])

    def test_successful_select_receipt_without_enchantment_is_not_success(self):
        world = EnchantWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("enchanting_table", _STATION)))
        _arrange_exchange(world, enchanted=False)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "select/take"):
            drive(EnchantItem(), ex, state)
        self.assertEqual(ex.acts, ["window/view", "window/act"])
        world.assert_exhausted()

    def test_inventory_full_on_enchant_take_or_stacked_book_replans(self):
        world = EnchantWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("enchanting_table", _STATION)))
        world.queue("window_view", _view(), _view())
        world.queue("window_act", ApiError(
            "inventory_full", "inventory is full",
            {"failed_op": 3, "done": [
                {"op": "put", "put": _ITEM, "count": 1, "to": "item"},
                {"op": "put", "put": "lapis_lazuli", "count": 1, "to": "lapis"},
                {"op": "select", "option": 0},
            ], "window": _view(_entry(_ITEM, enchantments=_ENCHANTMENTS))},
        ))
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "inventory_full"):
            drive(EnchantItem(), ex, state)
        world.assert_exhausted()

        world2 = EnchantWorld(items={"book": 2, "lapis_lazuli": 2}, empty_slots=0)
        world2.queue("advancements", _progress())
        world2.queue("find_blocks", _find(("enchanting_table", _STATION)))
        world2.queue("window_view", _view())
        ex2, state2 = world2.session()
        with self.assertRaisesRegex(Replan, "inventory_full"):
            drive(EnchantItem(), ex2, state2)
        self.assertEqual(ex2.acts, ["window/view"])
        world2.assert_exhausted()

    def test_unsupported_window_shape_is_rejected_before_any_put(self):
        world = EnchantWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("enchanting_table", _STATION)))
        world.queue("window_view", {"window": "enchantment", "sections": {"container": []}})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "item/lapis"):
            drive(EnchantItem(), ex, state)
        self.assertEqual(ex.acts, ["window/view"])

    def test_abort_after_view_never_sends_window_mutation(self):
        world = EnchantWorld()
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(("enchanting_table", _STATION)))
        world.queue("window_view", _view())
        ex, state = world.session()
        skill = EnchantItem()
        self.assertFalse(skill.step(ex, state))
        skill.abort()
        self.assertEqual(ex.acts, ["window/view"])
        world.assert_exhausted()

    def test_existing_enchanted_item_is_not_reenchanted(self):
        world = EnchantWorld(items={_ITEM: 1})
        world.enchanted.add(_ITEM)
        world.queue("advancements", _progress())
        ex, state = world.session()
        step, = drive(EnchantItem(), ex, state)
        self.assertTrue(step["held_product"])
        self.assertFalse(step["advancement_confirmed"])
        self.assertEqual(ex.acts, [])
        self.assertEqual(EnchantItem.material_plan({}, state), ())

    def test_table_plan_reserves_two_diamonds_and_lapis_without_duplicate_book(self):
        world = EnchantWorld(items={"book": 2, "diamond": 2, "obsidian": 4, "lapis_lazuli": 2})
        _, state = world.session()
        plan = EnchantItem.material_plan({}, state)
        self.assertEqual(sum(qty for item, qty, _ in plan if item == "book"), 2)
        self.assertIn(("diamond", 2, "consume"), plan)
        self.assertIn(("lapis_lazuli", 2, "consume"), plan)

    def test_quote_parser_requires_explicit_affordable_fields(self):
        self.assertEqual(_option(_view(options=_options()), 6, 2), (2, 5, 1))
        self.assertIsNone(_option(_view(options=[{"index": 1, "level_required": 5, "lapis_cost": 2, "available": False}]), 6, 3))
        self.assertEqual(_option({"window": "enchanting_table", "info": {"options": [
            {"index": 1, "level_cost": 5, "lapis_cost": 2},
        ]}}, 6, 2), (2, 5, 1))
        self.assertIsNone(_option(_view(options=[{"id": 1, "level": 1, "price": 1}]), 6, 3))


class EnchantMaterialSourceTests(unittest.TestCase):
    def test_sealed_mine_lapis_fifteen_blocks_away_is_swept(self):
        world = LapisMineWorld()
        ore = (15, 64, 1)
        world.blocks[ore] = "lapis_ore"
        ex, state = world.session()
        memo_for(state).record_seen("lapis_ore", "lapis_ore", ore)
        state.set_sealed_shelter({
            "pos": (0, 64, 0), "kind": "mine", "dim": "overworld",
            "scope": state.world_scope(), "mine_cells": [(0, 64, 0)],
        })
        skill = GatherEnchantLapis()
        self.assertEqual(skill.blocked(state), "")

        drive(skill, ex, state)

        self.assertEqual(state.count("lapis_lazuli"), 1)
        self.assertNotIn(ore, world.blocks)

    def test_ledger_bookshelf_supplies_book_without_nearby_cow_or_cane(self):
        shelf = (32, 64, 0)
        world = EnchantWorld(items={"diamond_pickaxe": 1, "diamond": 2, "obsidian": 4, "lapis_lazuli": 1},
                             at_table=False, xp=2)
        world.blocks.update({(x, 63, z): "stone" for x in range(-2, 36) for z in range(-2, 3)})
        world.blocks[shelf] = "bookshelf"
        ex, state = world.session()
        memo_for(state).record_seen("bookshelf", "bookshelf", shelf)
        self.assertEqual(enchant_book_material_evidence(state), ("book",))

        def find_shelf(w, *, types, radius, **_):
            if "bookshelf" not in (types or ()):
                return _find()
            near = [pos for pos in (shelf,) if dist(w.st["pos"], pos) <= radius]
            return {"blocks": [{"name": "bookshelf", "pos": list(pos)} for pos in near]}

        def cut(w, *, pos, collect, **_):
            self.assertTrue(collect)
            self.assertEqual(tuple(pos), shelf)
            w.blocks.pop(shelf)
            w.items["book"] = 3
            return {"dug": "bookshelf", "gained": {"book": 3}}

        world.queue("find_blocks", find_shelf, find_shelf)
        world.queue("dig", cut)
        skill = GatherEnchantBookMaterial()
        self.assertEqual(skill.blocked(state), "")

        drive(skill, ex, state)

        self.assertEqual(state.count("book"), 3)
        self.assertEqual(tuple(state.pos), (33.5, 64.0, 0.5))
        world.assert_exhausted()

    def test_single_book_and_table_materials_enchant_unenchanted_sword(self):
        world = EnchantWorld(items={
            "book": 1, "diamond": 2, "obsidian": 4, "lapis_lazuli": 1, "iron_sword": 1,
        }, at_table=False, xp=2)
        world.blocks[_TABLE] = "crafting_table"
        world.queue("advancements", _progress())
        world.queue("find_blocks", _find(), _find(("crafting_table", _TABLE)))
        _arrange_table_crafts(self, world, "enchanting_table")
        _arrange_exchange(world, item="iron_sword")
        ex, state = world.session()

        steps = drive(EnchantItem(), ex, state)

        evidence = next(step for step in steps if step["op"] == "enchantment_evidence")
        self.assertTrue(evidence["advancement_confirmed"])
        self.assertEqual(evidence["item"], "iron_sword")
        self.assertEqual(ex.acts[:2], ["craft", "place"])
        world.assert_exhausted()

    def test_remembered_cow_flock_at_thirty_two_blocks_is_rechecked_and_harvested(self):
        cow = {"id": 8, "name": "cow", "type": "animal", "pos": [31.5, 64.0, 0.5]}
        drop = {"id": 9, "type": "item", "item": "leatherx1", "pos": [31.5, 64.0, 1.5]}
        world = EnchantWorld(items={"iron_pickaxe": 1, "paper": 3}, at_table=False, xp=2)
        world.blocks.update({(x, 63, z): "stone" for x in range(-2, 36) for z in range(-2, 3)})
        ex, state = world.session()
        memo_for(state).record_landmark("cow_flock", (31, 64, 0), meta={"entity": "cow"})
        self.assertEqual(enchant_book_material_evidence(state), ("leather",))
        self.assertEqual(GatherEnchantBookMaterial.blocked(state), "")

        def walk(w, *, pos, entity_id, **_):
            self.assertIsNone(entity_id)
            w.st["pos"] = list(pos)
            return {"pos": w.st["pos"]}

        def pickup(w, *, pos, **_):
            self.assertEqual(list(pos), drop["pos"])
            w.st["pos"] = list(pos)
            w.items["leather"] = 1
            return {"pos": w.st["pos"]}

        def attack(w, *, entity_id, chase, stop_on, **_):
            self.assertEqual(entity_id, cow["id"])
            self.assertFalse(chase)
            self.assertEqual(tuple(stop_on), ("hurt", "death"))
            self.assertLessEqual(dist(w.st["pos"], cow["pos"]), 3)
            return {"hits": 3, "killed": True}

        world.queue("get_entities", {"entities": [cow]}, {"entities": [cow]}, {"entities": [cow]},
                    {"entities": [drop]})
        world.queue("move_to", walk, pickup)
        world.queue("attack", attack)

        drive(GatherEnchantBookMaterial(), ex, state)

        self.assertEqual(state.count("leather"), 1)
        world.assert_exhausted()
