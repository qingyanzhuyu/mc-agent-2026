"""Offline acceptance for Nether gold preparation and timed piglin bartering."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.furnace_lease import FurnaceLeaseBook
from mcagent.skills.nether_core import DistractPiglin
from mcagent.skills.nether_gold import prepare_nether_gold
from mcagent.skills.recipes import craft_recipe, has_craft_materials
from mcagent.skills.testing import drive

from test_stage2_nether_core import NetherWorld


_PIGLIN = {"id": 31, "type": "hostile", "name": "piglin", "pos": [4.5, 64.0, 0.5]}
_RECIPES = {"gold_ingot": ("gold_nugget", 9), "golden_boots": ("gold_ingot", 4),
            "golden_helmet": ("gold_ingot", 5)}


class GoldWorld(NetherWorld):
    def __init__(self, *, rewards=(), reward_pos=None, hurt_at=None, approaching_brute_at=None, **kwargs):
        super().__init__(**kwargs)
        self.rewards = tuple(rewards)
        self.reward_pos = reward_pos
        self.hurt_at = hurt_at
        self.approaching_brute_at = approaching_brute_at
        self.now = 0.0
        self.offers = []
        self.pending = None
        self.collected_at = []
        self.distracted = False

    def status(self, timeout=10):
        status = super().status(timeout)
        hostiles = [e for e in self.entities if e["type"] == "hostile"
                    and math.dist(status["pos"], e["pos"]) <= 24]
        if hostiles:
            nearest = min(hostiles, key=lambda e: math.dist(status["pos"], e["pos"]))
            status["nearest_hostile"] = {"name": nearest["name"], "id": nearest["id"],
                                         "dist": math.dist(status["pos"], nearest["pos"])}
        return status

    def sleep(self, seconds):
        self.now += seconds
        if self.hurt_at is not None and self.now >= self.hurt_at:
            self.st["health"] = 19
        if self.approaching_brute_at is not None and self.now >= self.approaching_brute_at:
            self.entities.append({"id": 32, "type": "hostile", "name": "piglin_brute", "pos": [0.5, 64.0, 5.5]})
            self.approaching_brute_at = None
        for _, sections in self.furnaces.values():
            if sections["input"] and sections["fuel"] and self.now >= 10:
                raw, = sections["input"]
                sections["output"] = [{"name": "gold_ingot", "count": raw["count"]}]
                sections["input"].clear()
        if self.pending and self.now >= self.pending[0]:
            _, loot, pos = self.pending
            self.pending = None
            if loot:
                self._eid += 1
                self.entities.append({"id": self._eid, "type": "item", "name": "item", "item": f"{loot}x1", "pos": pos})
            if not self.armor:
                self.distracted = True

    def advancements(self, status="completed", include_recipes=False):
        return {"ready": True, "advancements": ([{"id": "minecraft:nether/distract_piglin", "status": "completed"}]
                                                if self.distracted else [])}

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.aimed_at = next(e for e in self.entities if e["id"] == entity_id)
        return {"yaw": 0, "pitch": 0}

    def drop(self, item, count=1, *, stop_on=None):
        if item == "gold_ingot":
            if self.pending is not None:
                raise AssertionError("next ingot thrown before the previous piglin finished")
            if self.aimed_at["name"] != "piglin":
                raise AssertionError("gold offered to the wrong mob")
            attempt = len(self.offers)
            self.offers.append(self.now)
            loot = self.rewards[attempt] if attempt < len(self.rewards) else None
            self.pending = (self.now + 7, loot, self.reward_pos or self.aimed_at["pos"])
        return super().drop(item, count, stop_on=stop_on)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if entity_id is not None:
            self.collected_at.append(self.now)
            target = next(e for e in self.entities if e["id"] == entity_id)
            pos = target["pos"]
            # Stand just outside the piglin's hitbox, within item pickup range.
            pos = [pos[0] - 0.45, *pos[1:]]
            entity_id = None
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)

    def craft(self, item, count=1, *, stop_on=None):
        if not self.find_blocks(types=["crafting_table"], radius=4, limit=1)["blocks"]:
            raise AssertionError("requested 3×3 recipe without a nearby table")
        ingredient, quantity = _RECIPES[item]
        self._consume(ingredient, count * quantity)
        self.items[item] = self.items.get(item, 0) + count
        self.calls.append(("craft", {"item": item, "count": count}))
        return {"crafted": item, "gained": count}

    def dig(self, pos, collect=True, *, stop_on=None):
        dug = self.blocks.get(tuple(pos))
        if dug == "nether_gold_ore":
            if self.held.get("name") != "wooden_pickaxe":
                raise AssertionError("mining without an equipped pickaxe")
            result = super().dig(pos, collect=False, stop_on=stop_on)
            self.items["gold_nugget"] = self.items.get("gold_nugget", 0) + 6
            return result
        return super().dig(pos, collect=collect, stop_on=stop_on)


class NetherGoldBarterTests(unittest.TestCase):
    def test_gold_recipes_consume_exact_materials_at_table(self):
        for item, (ingredient, quantity) in _RECIPES.items():
            with self.subTest(item=item):
                self.assertFalse(has_craft_materials(item, {ingredient: quantity - 1}))
                world = GoldWorld(blocks={(1, 64, 0): "crafting_table"}, items={ingredient: quantity})
                ex, state = world.session()
                drive(craft_recipe(ex, state, item), ex)
                self.assertEqual((state.count(item), state.count(ingredient)), (1, 0))

    def test_distract_preparation_uses_existing_ingot_or_crafts_only_one(self):
        ore = (0, 64, 2)
        for gold, ingredients in (("gold_ingot", 1), ("gold_nugget", 9), ("gold_nugget", 18)):
            with self.subTest(gold=gold, ingredients=ingredients):
                world = GoldWorld(blocks={(1, 64, 0): "crafting_table", ore: "nether_gold_ore"},
                                  items={gold: ingredients, "wooden_pickaxe": 1})
                ex, state = world.session()
                drive(prepare_nether_gold(ex, state, wear=False), ex)
                self.assertEqual(state.count("gold_ingot"), 1)
                self.assertEqual(state.count("gold_nugget"), ingredients - 9 if gold == "gold_nugget" else 0)
                self.assertEqual(world.blocks[ore], "nether_gold_ore")
                self.assertFalse(world.armor)

    def test_mines_with_wood_pick_skips_lava_and_cliff_then_equips_gold_boots(self):
        safe = {(x, y, 2): "nether_gold_ore" for x in (-2, -1, 0, 1) for y in (64, 65)}
        lava_ore = (2, 64, 0)
        cliff_ore = (-2, 64, 0)
        blocks = {**safe, lava_ore: "nether_gold_ore", (2, 63, 0): "lava",
                  cliff_ore: "nether_gold_ore", (-2, 63, 0): "air"}
        world = GoldWorld(blocks=blocks, items={"wooden_pickaxe": 1, "crafting_table": 1}, dimension="nether")
        ex, state = world.session()
        self.assertEqual(DistractPiglin.blocked(state), "")
        drive(prepare_nether_gold(ex, state), ex)
        self.assertEqual(world.armor["feet"]["name"], "golden_boots")
        self.assertGreaterEqual(state.count("gold_ingot"), 1)
        self.assertIn(lava_ore, world.blocks)
        self.assertIn(cliff_ore, world.blocks)

    def test_smelt_raw_gold_in_reachable_idle_furnace_without_a_pick(self):
        furnace = (1, 64, 0)
        world = GoldWorld(blocks={furnace: "furnace"}, items={"raw_gold": 1, "coal": 1},
                          furnaces={furnace: ("furnace", {"input": [], "fuel": [], "output": []})})
        ex, state = world.session()
        clock = SimpleNamespace(monotonic=lambda: world.now, sleep=world.sleep)
        book = FurnaceLeaseBook(clock=clock.monotonic)
        self.assertEqual(DistractPiglin.blocked(state), "")
        with (patch("mcagent.skills.nether_gold.time", clock),
              patch("mcagent.skills.furnace_lease.lease_book_for", return_value=book),
              patch("mcagent.skills.nether_gold.lease_book_for", return_value=book)):
            drive(prepare_nether_gold(ex, state), ex)
        self.assertEqual((state.count("raw_gold"), state.count("gold_ingot")), (0, 1))

    def test_barter_converts_nuggets_in_range_of_piglin(self):
        world = GoldWorld(blocks={(-1, 64, 0): "crafting_table"}, items={"gold_nugget": 9, "wooden_pickaxe": 1},
                          entities=[_PIGLIN], rewards=("crying_obsidian",))
        state = self._drive_timed(world)
        self.assertEqual((state.count("gold_nugget"), state.count("crying_obsidian"), len(world.offers)), (0, 1, 1))

    def test_barter_equips_crafted_boots_before_offering_near_multiple_piglins(self):
        other = {**_PIGLIN, "id": 33, "pos": [0.5, 64.0, 4.5]}
        world = GoldWorld(items={"gold_ingot": 5, "crafting_table": 1},
                          entities=[_PIGLIN, other], rewards=("crying_obsidian",))
        state = self._drive_timed(world)
        self.assertEqual((world.armor["feet"]["name"], state.count("crying_obsidian")), ("golden_boots", 1))
        self.assertEqual(len(world.offers), 1)
        self.assertFalse(world.distracted)  # Already armored when the piglin took the gold.

    def _drive_timed(self, world, *, mode="barter_crying_obsidian"):
        ex, state = world.session()
        skill = DistractPiglin(mode=mode)
        clock = SimpleNamespace(monotonic=lambda: world.now, sleep=world.sleep)
        with patch("mcagent.skills.nether_core.time", clock):
            drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        return state

    def test_second_offer_after_seven_second_reward_and_collects_both_trades(self):
        old_drop = {"id": 35, "type": "item", "name": "item", "item": "crying_obsidianx1", "pos": [0.5, 64, 3.5]}
        world = GoldWorld(items={"gold_ingot": 3}, entities=[_PIGLIN, old_drop],
                          rewards=("ender_pearl", "crying_obsidian"))
        state = self._drive_timed(world)
        self.assertEqual((state.count("ender_pearl"), state.count("crying_obsidian"), state.count("gold_ingot")), (1, 1, 1))
        first, second = world.offers
        self.assertGreaterEqual(second - first, 7)
        self.assertEqual(len(world.collected_at), 2)
        self.assertTrue(all(t >= offer + 7 for t, offer in zip(world.collected_at, world.offers)))
        self.assertIn(old_drop, world.entities)

    def test_barter_picks_up_a_drop_five_blocks_away_across_a_dry_step(self):
        for x, y in ((5, 65), (9, 65), (9, 63)):
            with self.subTest(x=x, y=y):
                blocks = {(i, y - 1, 0): "netherrack" for i in range(5, x + 1)}
                if y < 64:
                    blocks.update({(i, 63, 0): "air" for i in range(5, x + 1)})
                world = GoldWorld(blocks=blocks, items={"gold_ingot": 1}, entities=[_PIGLIN],
                                  rewards=("crying_obsidian",), reward_pos=[x + 0.5, y, 0.5])
                state = self._drive_timed(world)
                self.assertEqual(state.count("crying_obsidian"), 1)

    def test_barter_does_not_pick_up_across_an_obstructed_or_unsafe_step(self):
        for y, blocks in (
            (65, {(5, 64, 0): "netherrack", (4, 66, 0): "netherrack"}),  # No jump headroom.
            (65, {(5, 64, 0): "netherrack", (5, 65, 1): "lava"}),
            (65, {}),                                                     # Open gap.
            (66, {(5, 64, 0): "netherrack", (5, 65, 0): "netherrack"}),  # Two-block rise.
        ):
            with self.subTest(y=y, blocks=blocks):
                world = GoldWorld(blocks=blocks, items={"gold_ingot": 1}, entities=[_PIGLIN],
                                  rewards=("crying_obsidian",), reward_pos=[5.5, y, 0.5])
                with self.assertRaisesRegex(Replan, "交易预算"):
                    self._drive_timed(world)
                self.assertEqual(world.collected_at, [])

    def test_barter_closes_distance_to_a_piglin_a_step_higher(self):
        piglin = {**_PIGLIN, "pos": [10.5, 65, 0.5]}
        blocks = {(i, 64, 0): "netherrack" for i in range(5, 11)}
        world = GoldWorld(blocks=blocks, items={"gold_ingot": 1}, entities=[piglin], rewards=("crying_obsidian",),
                          armor={"feet": {"name": "golden_boots", "count": 1}})
        self.assertEqual(self._drive_timed(world).count("crying_obsidian"), 1)

    def test_barter_accepts_new_secondary_loot_after_spending_the_last_ingot(self):
        for item in ("ender_pearl", "obsidian"):
            with self.subTest(item=item):
                world = GoldWorld(items={"gold_ingot": 1, item: 1}, entities=[_PIGLIN], rewards=(item,))
                state = self._drive_timed(world)
                self.assertEqual((len(world.offers), state.count(item), state.count("crying_obsidian")), (1, 2, 0))

    def test_hurt_while_waiting_stops_before_spending_next_ingot(self):
        world = GoldWorld(items={"gold_ingot": 2}, entities=[_PIGLIN], rewards=("crying_obsidian",), hurt_at=2.5)
        with self.assertRaisesRegex(Replan, "受伤"):
            self._drive_timed(world)
        self.assertEqual((len(world.offers), world.items["gold_ingot"], world.collected_at), (1, 1, []))

    def test_brute_behind_nearest_piglin_stops_current_wait(self):
        world = GoldWorld(items={"gold_ingot": 2}, entities=[_PIGLIN], rewards=("crying_obsidian",),
                          approaching_brute_at=2.5, armor={"feet": {"name": "golden_boots", "count": 1}})
        with self.assertRaisesRegex(Replan, "piglin_brute"):
            self._drive_timed(world)
        self.assertLess(world.now, 6)
        self.assertEqual((len(world.offers), world.items["gold_ingot"], world.collected_at), (1, 1, []))

    def test_stops_after_eight_offers_when_no_trade_produces_obsidian(self):
        world = GoldWorld(items={"gold_ingot": 10}, entities=[_PIGLIN],
                          armor={"feet": {"name": "golden_boots", "count": 1}})
        with self.assertRaisesRegex(Replan, "交易预算"):
            self._drive_timed(world)
        self.assertEqual((len(world.offers), world.items["gold_ingot"]), (8, 2))

    def test_distract_checks_progress_before_putting_on_gold_boots(self):
        world = GoldWorld(items={"gold_ingot": 1, "golden_boots": 1}, entities=[_PIGLIN])
        state = self._drive_timed(world, mode="distract")
        self.assertTrue(world.distracted)
        self.assertEqual((state.count("gold_ingot"), world.armor["feet"]["name"]), (0, "golden_boots"))

    def test_distract_does_not_make_boots_even_if_it_can_afford_them(self):
        world = GoldWorld(items={"gold_ingot": 5, "crafting_table": 1}, entities=[_PIGLIN])
        state = self._drive_timed(world, mode="distract")
        self.assertEqual(state.count("gold_ingot"), 4)
        self.assertEqual(state.count("golden_boots"), 0)

    def test_brute_is_not_a_trade_target(self):
        world = GoldWorld(items={"gold_ingot": 1}, entities=[{**_PIGLIN, "name": "piglin_brute"}])
        with self.assertRaises(EnvBlocked) as ctx:
            self._drive_timed(world, mode="distract")
        self.assertEqual(ctx.exception.missing_predicate, "piglin")
        self.assertEqual(world.items["gold_ingot"], 1)
