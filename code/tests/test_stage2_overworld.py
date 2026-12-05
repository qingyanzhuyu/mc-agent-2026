"""Stage 2 Batch 2C Overworld T2 Quick Wins 离线单测。"""
from __future__ import annotations

from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.loop.objective_opportunities import immediate_opportunity_ready
from mcagent.loop.side_goal_prep import golem_iron_supply
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import REGISTRY, contract_errors
from mcagent.skills.string_gather import string_source_observed
import mcagent.skills.t2_overworld as t2
from mcagent.skills.t2_overworld import (
    BiomeQuickAction, CatchAquaticMob, HarvestHoneyAndWax, MakeSignGlow,
    SniperDuel, SummonIronGolem, TameAnimal,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for, reset_all_world_memos
from test_stage2_workstations import WorkstationWorld


def _flat_floor(x0=-5, x1=5, z0=-5, z1=5, y=63, block="stone"):
    return {(x, y, z): block for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)}


class OverworldTestWorld(GridWorld):
    def __init__(self, pos=(0.5, 64.0, 0.5), blocks=None, items=None, entities=None, dimension="overworld",
                 *, honey_levels=None, scan_honey_levels=None):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st["dimension"] = dimension
        self.entities: list[dict] = list(entities or [])
        self.armor: dict[str, dict] = {}
        self.held: dict | None = None
        self.adv_completed: set[str] = set()
        self.fail_move_to: Exception | None = None
        self.instant_golem: bool = False
        self.tame_after_feeds: int = 1
        self._feeds: dict[int, int] = {}
        self.written_signs: set[tuple[int, int, int]] = set()
        self._furnaces: dict[tuple[int, int, int], dict[str, list[dict]]] = {}
        self.honey_levels = {} if honey_levels is None else honey_levels
        self.scan_honey_levels = self.honey_levels if scan_honey_levels is None else scan_honey_levels

    def wait_ready(self, timeout=120):
        return self.status()

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        inv["armor"] = dict(self.armor)
        if self.held:
            inv["held"] = dict(self.held)
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        res = super().equip(item, slot=slot, stop_on=stop_on)
        if slot in ("head", "torso", "legs", "feet"):
            self.armor[slot] = {"name": item, "count": 1, "durability": [65, 65]}
        elif slot == "hand":
            self.held = {"name": item, "count": 1}
        return res

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if self.fail_move_to is not None:
            self.calls.append(("move_to", {"x": x, "z": z, "y": y, "pos": pos}))
            raise self.fail_move_to
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)

    def get_block(self, pos):
        block = super().get_block(pos)
        if tuple(pos) in self.honey_levels:
            block["properties"] = {"honey_level": self.honey_levels[tuple(pos)]}
        elif block["name"] in ("campfire", "soul_campfire"):
            block["properties"] = {"lit": True}
        elif block["name"] == "water":
            block["properties"] = {"level": 0}
        return block

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        self.calls.append(("find_blocks", {"types": types, "radius": radius, "limit": limit}))
        wanted = {t.removeprefix("minecraft:") for t in (types or ())}
        px, py, pz = self.st["pos"]
        hits = []
        for pos, name in self.blocks.items():
            if wanted and name not in wanted:
                continue
            d = math.dist((px, py, pz), (pos[0] + 0.5, pos[1] + 0.5, pos[2] + 0.5))
            if d <= radius:
                hit = {"name": name, "pos": list(pos), "dist": d}
                if pos in self.scan_honey_levels:
                    hit["properties"] = {"honey_level": self.scan_honey_levels[pos]}
                hits.append(hit)
        hits.sort(key=lambda h: h["dist"])
        return {"blocks": hits[:limit]}

    def get_entities(self, radius=32, types=None):
        self.calls.append(("get_entities", {"radius": radius, "types": types}))
        wanted = {t.removeprefix("minecraft:") for t in (types or ())}
        px, py, pz = self.st["pos"]
        out = []
        for ent in self.entities:
            if wanted and ent.get("name") not in wanted and ent.get("type") not in wanted:
                continue
            if math.dist((px, py, pz), ent["pos"]) <= radius:
                out.append(dict(ent))
        return {"entities": out}

    def advancements(self, status="completed", include_recipes=False):
        return {"ready": True, "advancements": [{"id": a, "status": "completed"} for a in sorted(self.adv_completed)]}

    def dig(self, pos, collect=True, *, stop_on=None):
        self.invalidate_block_cache(pos)
        self.calls.append(("dig", {"pos": list(pos), "collect": collect}))
        dug = self.blocks.pop(tuple(pos), "air")
        if dug in ("copper_ore", "deepslate_copper_ore") and collect:
            self.items["raw_copper"] = self.items.get("raw_copper", 0) + 3
        elif dug != "air" and collect:
            self.items[dug] = self.items.get(dug, 0) + 1
        return {"dug": dug}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))

        def _take_any(names, qty):
            if sum(self.items.get(n, 0) for n in names) < qty:
                raise ApiError("missing_item", f"缺少 {names[0]}")
            rem = qty
            for n in names:
                got = min(self.items.get(n, 0), rem)
                if got:
                    self.items[n] -= got
                    rem -= got
                if not rem:
                    break

        logs = ("oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log", "cherry_log", "mangrove_log", "pale_oak_log")
        planks = ("oak_planks", "birch_planks", "spruce_planks", "jungle_planks", "acacia_planks", "dark_oak_planks", "cherry_planks", "mangrove_planks", "pale_oak_planks")
        if item == "iron_block":
            _take_any(("iron_ingot",), 9 * count)
            self.items["iron_block"] = self.items.get("iron_block", 0) + count
        elif item == "bucket":
            _take_any(("iron_ingot",), 3 * count)
            self.items["bucket"] = self.items.get("bucket", 0) + count
        elif item == "shears":
            _take_any(("iron_ingot",), 2 * count)
            self.items["shears"] = self.items.get("shears", 0) + count
        elif item == "copper_block":
            _take_any(("copper_ingot",), 9 * count)
            self.items["copper_block"] = self.items.get("copper_block", 0) + count
        elif item == "oak_sign":
            _take_any(("oak_planks",), 6 * count)
            _take_any(("stick",), count)
            self.items["oak_sign"] = self.items.get("oak_sign", 0) + 3 * count
        elif item.endswith("_planks"):
            log = item.removesuffix("_planks") + "_log"
            _take_any((log,), count)
            self.items[item] = self.items.get(item, 0) + 4 * count
        elif item == "stick":
            _take_any(planks, 2 * count)
            self.items["stick"] = self.items.get("stick", 0) + 4 * count
        elif item == "crafting_table":
            _take_any(planks, 4 * count)
            self.items["crafting_table"] = self.items.get("crafting_table", 0) + count
        elif item == "campfire":
            _take_any(logs, 3 * count)
            _take_any(("stick",), 3 * count)
            _take_any(("coal", "charcoal"), count)
            self.items["campfire"] = self.items.get("campfire", 0) + count
        elif item == "glass_bottle":
            _take_any(("glass",), 3 * count)
            self.items["glass_bottle"] = self.items.get("glass_bottle", 0) + 3 * count
        elif item == "wooden_axe":
            _take_any(planks, 3 * count)
            _take_any(("stick",), 2 * count)
            self.items["wooden_axe"] = self.items.get("wooden_axe", 0) + count
        elif item == "brush":
            _take_any(("copper_ingot",), count)
            _take_any(("feather",), count)
            _take_any(("stick",), count)
            self.items["brush"] = self.items.get("brush", 0) + count
        elif item == "leather_boots":
            _take_any(("leather",), 4 * count)
            self.items["leather_boots"] = self.items.get("leather_boots", 0) + count
        elif item == "dried_ghast":
            _take_any(("soul_sand",), count)
            _take_any(("ghast_tear",), 8 * count)
            self.items["dried_ghast"] = self.items.get("dried_ghast", 0) + count
        elif item == "tripwire_hook":
            _take_any(("iron_ingot",), count)
            _take_any(("stick",), count)
            _take_any(planks, count)
            self.items["tripwire_hook"] = self.items.get("tripwire_hook", 0) + 2 * count
        elif item == "crossbow":
            _take_any(("stick",), 3 * count)
            _take_any(("iron_ingot",), count)
            _take_any(("string",), 2 * count)
            _take_any(("tripwire_hook",), count)
            self.items["crossbow"] = self.items.get("crossbow", 0) + count
        return {"crafted": item, "count": count}

    def _furnace_at(self, pos):
        key = tuple(pos)
        return self._furnaces.setdefault(key, {"input": [], "fuel": [], "output": []})

    def window_view(self, target, *, stop_on=None):
        pos = tuple(target["pos"])
        self.calls.append(("window_view", {"pos": list(pos)}))
        kind = self.blocks.get(pos, "furnace")
        sec = self._furnace_at(pos)
        return {
            "window": kind,
            "target": kind,
            "sections": {k: [dict(x) for x in v] for k, v in sec.items()},
        }

    def window_act(self, target, ops, *, stop_on=None):
        pos = tuple(target["pos"])
        self.calls.append(("window_act", {"pos": list(pos), "ops": ops}))
        sec = self._furnace_at(pos)
        done = []
        for op in ops:
            if op["op"] == "put":
                item, cnt, to = op["item"], int(op["count"]), op["to"]
                if self.items.get(item, 0) < cnt:
                    raise ApiError("missing_item", f"缺少 {item}")
                self.items[item] -= cnt
                sec[to].append({"name": item, "count": cnt, "slot": 0})
                done.append({"op": "put", "item": item, "count": cnt, "to": to})
            elif op["op"] == "take":
                frm = op["from"]
                took = {}
                for entry in list(sec[frm]):
                    name, cnt = entry["name"], int(entry["count"])
                    self.items[name] = self.items.get(name, 0) + cnt
                    took[name] = took.get(name, 0) + cnt
                sec[frm].clear()
                done.append({"op": "take", "from": frm, "took": took})
        if sec["input"] and sec["fuel"]:
            for entry in list(sec["input"]):
                if entry["name"] == "raw_copper":
                    sec["output"].append({"name": "copper_ingot", "count": entry["count"], "slot": 2})
            sec["input"].clear()
        return {"ok": True, "done": done}

    def place(self, item, pos=None, *, stop_on=None):
        res = super().place(item, pos=pos, stop_on=stop_on)
        if self.instant_golem and item == "carved_pumpkin":
            hx, hy, hz = pos
            for x in range(hx - 1, hx + 2):
                for z in range(hz - 1, hz + 2):
                    for y in (hy, hy - 1, hy - 2):
                        if self.blocks.get((x, y, z)) in ("iron_block", "carved_pumpkin"):
                            self.blocks.pop((x, y, z), None)
        return res

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": pos, "entity_id": entity_id, "item": item}))
        if item:
            self._need(item)
        if item == "glow_ink_sac":
            if pos is None or tuple(pos) not in self.written_signs:
                return {"changed": False}
            self.items["glow_ink_sac"] -= 1
            self.adv_completed.add("minecraft:husbandry/make_a_sign_glow")
            return {"changed": True}
        if item == "water_bucket" and entity_id is not None:
            ent = next((e for e in self.entities if e["id"] == entity_id), None)
            if ent:
                self.entities.remove(ent)
                self.items["water_bucket"] -= 1
                b = f"{ent['name']}_bucket"
                self.items[b] = self.items.get(b, 0) + 1
                return {"changed": True}
        if item in ("bone", "cod", "salmon") and entity_id is not None:
            ent = next((e for e in self.entities if e["id"] == entity_id), None)
            if ent:
                self.items[item] -= 1
                self._feeds[entity_id] = self._feeds.get(entity_id, 0) + 1
                if self._feeds[entity_id] >= self.tame_after_feeds:
                    ent["tamed"] = True
                return {"changed": True, "tamed": bool(ent.get("tamed"))}
        if item == "bucket" and pos is not None:
            if self.blocks.get(tuple(pos)) == "water":
                self.items["bucket"] -= 1
                self.items["water_bucket"] = self.items.get("water_bucket", 0) + 1
                return {"changed": True}
        if item == "water_bucket" and pos is not None:
            self.items["water_bucket"] -= 1
            self.items["bucket"] = self.items.get("bucket", 0) + 1
            self.blocks[(pos[0], pos[1] + 1, pos[2])] = "water"
            return {"changed": True}
        if item == "shears" and pos is not None:
            if self.blocks.get(tuple(pos)) in ("bee_nest", "beehive"):
                self.items["honeycomb"] = self.items.get("honeycomb", 0) + 3
                return {"changed": True}
            if self.blocks.get(tuple(pos)) == "pumpkin":
                self.blocks[tuple(pos)] = "carved_pumpkin"
                self.invalidate_block_cache(pos)
                return {"changed": True, "after": {"name": "carved_pumpkin"}}
        if item == "glass_bottle" and pos is not None:
            self.items["glass_bottle"] -= 1
            self.items["honey_bottle"] = self.items.get("honey_bottle", 0) + 1
            return {"changed": True}
        if item == "honeycomb" and pos is not None:
            key = tuple(pos)
            old = self.blocks.get(key, "air")
            if not old.startswith("waxed_"):
                self.items["honeycomb"] -= 1
                self.blocks[key] = f"waxed_{old}"
                return {"changed": True}
        if item and item.endswith("_axe") and pos is not None:
            key = tuple(pos)
            old = self.blocks.get(key, "air")
            if old.startswith("waxed_"):
                self.blocks[key] = old.removeprefix("waxed_")
                return {"changed": True}
        if item == "brush" and entity_id is not None:
            self.items["armadillo_scute"] = self.items.get("armadillo_scute", 0) + 1
            return {"changed": True}
        return {"changed": False}

    def shoot(self, entity_id=None, pos=None, weapon="bow", charge_ms=1100, *, stop_on=None):
        self.calls.append(("shoot", {"entity_id": entity_id, "pos": pos, "weapon": weapon, "charge_ms": charge_ms}))
        if self.items.get("arrow", 0) > 0:
            self.items["arrow"] -= 1
        return {"fired": True, "weapon": weapon}


class RangedSuppliesTests(unittest.TestCase):
    def test_village_trade_spends_emeralds_on_missing_ranged_supplies(self):
        for item, price in (("crossbow", 3), ("bow", 2), ("arrow", 1), ("fishing_rod", 2)):
            with self.subTest(item=item):
                world = WorkstationWorld(
                    items={"emerald": price, "stick": 32},
                    entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [2.5, 64, 0.5]}],
                    merchant_options=[
                        {"index": 0, "give": [{"name": "stick", "count": 32}],
                         "get": {"name": "emerald", "count": 1}},
                        {"index": 1, "give": [{"name": "emerald", "count": price}],
                         "get": {"name": item, "count": 1}},
                    ],
                )
                world.st["is_day"] = True
                ex, state = world.session()
                drive(REGISTRY["trade_villager"](), ex, state)
                self.assertEqual((state.count(item), state.count("emerald"), state.count("stick")), (1, 0, 32))

    def test_village_trade_sells_for_emeralds_when_short_or_already_supplied(self):
        for items in ({"emerald": 1}, {"emerald": 2, "crossbow": 1}):
            with self.subTest(items=items):
                world = WorkstationWorld(
                    items={**items, "stick": 32},
                    entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [2.5, 64, 0.5]}],
                    merchant_options=[
                        {"index": 0, "give": [{"name": "stick", "count": 32}],
                         "get": {"name": "emerald", "count": 1}},
                        {"index": 1, "give": [{"name": "emerald", "count": 2}],
                         "get": {"name": "crossbow", "count": 1}},
                    ],
                )
                world.st["is_day"] = True
                ex, state = world.session()
                drive(REGISTRY["trade_villager"](), ex, state)
                self.assertEqual(state.count("emerald"), items["emerald"] + 1)
                self.assertEqual(state.count("crossbow"), items.get("crossbow", 0))

    def test_protected_player_can_use_older_local_spider_sighting(self):
        for y, is_day, age, spider_dy, hostile, expected in (
            (64, True, 180, 0, False, True),
            (30, False, 180, 0, False, True),
            (64, True, 181, 0, True, False),
            (64, True, 120, -6, True, False),
            (64, False, 120, 0, False, False),
        ):
            with self.subTest(y=y, is_day=is_day, age=age, spider_dy=spider_dy):
                world = OverworldTestWorld(pos=(0.5, y, 0.5), items={"string": 1, "stone_sword": 1, "shield": 1})
                if hostile:
                    world.st["nearest_hostile"] = {"id": 7, "name": "spider", "dist": 4}
                _, state = world.session()
                now = 100.0
                memo = WorldResourceMemo(clock=lambda: now)
                memo.record_objective_entities(state.world_scope(), [
                    {"id": 7, "name": "spider", "type": "hostile", "pos": [4.5, y + spider_dy, 0.5]},
                ])
                now += age
                self.assertIs(string_source_observed(state, memo, is_day=is_day), expected)


class RegistryContractTests(unittest.TestCase):
    def test_all_seven_skills_registered_with_clean_contracts(self):
        expected = {
            "summon_iron_golem": SummonIronGolem,
            "sniper_duel": SniperDuel,
            "make_sign_glow": MakeSignGlow,
            "catch_aquatic_mob": CatchAquaticMob,
            "tame_animal": TameAnimal,
            "harvest_honey_wax": HarvestHoneyAndWax,
            "biome_quick_action": BiomeQuickAction,
        }
        for name, cls in expected.items():
            self.assertIs(REGISTRY.get(name), cls)
            self.assertEqual(contract_errors(cls), [], name)
            self.assertEqual(cls.verified, "offline" if cls is TameAnimal else "live", name)
        self.assertIsNotNone(t2)


class ReadyOverworldScoreTests(unittest.TestCase):
    def test_funded_golem_is_immediate_without_diamond_progress(self):
        world = OverworldTestWorld(blocks=_flat_floor(), items={
            "carved_pumpkin": 1, "iron_block": 4, "stone_pickaxe": 1,
        })
        world.st["is_day"] = True
        _, state = world.session()
        self.assertTrue(immediate_opportunity_ready("summon_iron_golem", state, state.st, memo_for(state)))
        ranked = rank_actionable_goals(state, (GOAL_MAP["summon_iron_golem"],))
        self.assertEqual([step.step_goal.id for step in ranked], ["summon_iron_golem"])
        self.assertFalse(immediate_opportunity_ready(
            "summon_iron_golem", state, {**state.st, "in_water": True}, memo_for(state),
        ))
        world.items["stone_pickaxe"] = 0
        state.set_inventory(world.inventory())
        self.assertFalse(immediate_opportunity_ready("summon_iron_golem", state, state.st, memo_for(state)))

    def test_shiny_gear_does_not_reserve_early_iron_again(self):
        _, state = OverworldTestWorld(items={"pumpkin": 1, "iron_ingot": 38, "iron_pickaxe": 1}).session()
        self.assertTrue(SummonIronGolem.blocked(state))
        state.completed_advancements.add("minecraft:story/shiny_gear")
        self.assertEqual(SummonIronGolem.blocked(state), "")

    def test_distant_pumpkin_opens_stocked_iron_preparation(self):
        world = OverworldTestWorld(blocks=_flat_floor(), items={
            "iron_ingot": 24, "raw_iron": 14, "iron_pickaxe": 1, "crafting_table": 1, "furnace": 1, "coal": 2,
        })
        world.st["is_day"] = True
        _, state = world.session()
        state.completed_advancements.add("minecraft:story/shiny_gear")
        memo = memo_for(state)
        memo.record_seen("pumpkin", "pumpkin", (50, 64, 0))
        requirement, skill, args = golem_iron_supply(state, memo)[0]
        self.assertEqual((requirement, skill, dict(args)), (
            "iron_ingot>=38", "smelt_iron", {"count": 14, "stock_only": True, "async_lease": False},
        ))
        self.assertTrue(REGISTRY[skill](**dict(args)).can_start(state))

    def test_walks_to_a_known_distant_carved_pumpkin_then_builds(self):
        pumpkin = (50, 64, 0)
        world = OverworldTestWorld(blocks={**_flat_floor(-5, 55), pumpkin: "carved_pumpkin"}, items={
            "iron_block": 4, "stone_pickaxe": 1,
        })
        world.st["is_day"] = True
        world.instant_golem = True
        ex, state = world.session()
        memo_for(state).record_seen("pumpkin", "carved_pumpkin", pumpkin)
        skill = SummonIronGolem()
        drive(skill, ex, state)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [pumpkin])
        self.assertEqual(ex.acts[0], "move_to")
        self.assertEqual(state.count("iron_block"), 0)
        self.assertEqual(skill.verify_done(state), "")

    def test_breeding_accepts_hay_or_one_seed_for_observed_adult_pairs(self):
        for species, distance, items in (
            ("cow", 12, {"hay_block": 1}),
            ("chicken", 11, {"wheat_seeds": 1}),
        ):
            with self.subTest(species=species):
                world = OverworldTestWorld(blocks=_flat_floor(), items=items)
                world.st["is_day"] = True
                _, state = world.session()
                memo = WorldResourceMemo()
                first = {"id": 1, "type": "animal", "name": species, "pos": [distance, 64, 0.5], "health": 4}
                memo.record_objective_entities(state.world_scope(), [first, first])
                self.assertFalse(immediate_opportunity_ready("breed_an_animal", state, state.st, memo))
                second = {**first, "id": 2, "pos": [distance + 1, 64, 0.5]}
                memo.record_objective_entities(state.world_scope(), [first, second])
                self.assertTrue(immediate_opportunity_ready("breed_an_animal", state, state.st, memo))

    def test_crossbow_opportunity_needs_safe_daylight_and_funded_recipe(self):
        world = OverworldTestWorld(blocks={**_flat_floor(), (2, 64, 0): "crafting_table"}, items={
            "string": 2, "iron_ingot": 4, "flint": 1, "feather": 1,
            "oak_planks": 4, "stick": 1, "iron_pickaxe": 1,
        })
        world.st["is_day"] = True
        _, state = world.session()
        memo = memo_for(state)
        self.assertTrue(immediate_opportunity_ready("ol_betsy", state, state.st, memo))
        self.assertFalse(immediate_opportunity_ready("ol_betsy", state, {**state.st, "is_day": False}, memo))
        ranked = rank_actionable_goals(state, (GOAL_MAP["mine_diamond"], GOAL_MAP["ol_betsy"]))
        self.assertEqual(ranked[0].step_goal.id, "ol_betsy")
        inv = world.inventory()
        next(row for row in inv["items"] if row["name"] == "iron_pickaxe")["durability"] = [3, 250]
        state.set_inventory(inv)
        self.assertFalse(immediate_opportunity_ready("ol_betsy", state, state.st, memo))
        world.items["stick"] = 0
        state.set_inventory(world.inventory())
        self.assertFalse(immediate_opportunity_ready("ol_betsy", state, state.st, memo))


class SummonIronGolemTests(unittest.TestCase):
    def _assert_t_shape(self, placed_iron, pumpkin_pos):
        self.assertEqual(len(placed_iron), 4)
        base = min(placed_iron, key=lambda p: p[1])
        bx, by, bz = base
        self.assertIn((bx, by + 1, bz), placed_iron)
        self.assertEqual(pumpkin_pos, (bx, by + 2, bz))
        arms = sorted(p for p in placed_iron if p not in (base, (bx, by + 1, bz)))
        self.assertEqual(len(arms), 2)
        self.assertTrue(
            arms == [(bx - 1, by + 1, bz), (bx + 1, by + 1, bz)]
            or arms == [(bx, by + 1, bz - 1), (bx, by + 1, bz + 1)]
        )

    def test_happy_path_with_iron_blocks_and_t_shape(self):
        world = OverworldTestWorld(blocks=_flat_floor(), items={"iron_block": 4, "carved_pumpkin": 1, "stone_pickaxe": 1})
        world.instant_golem = True
        ex, state = world.session()
        before = {"carved_pumpkin": 1}
        skill = SummonIronGolem()
        drive(skill, ex, state)
        placed = [(c[1]["item"], tuple(c[1]["pos"])) for c in world.calls if c[0] == "place"]
        self.assertEqual([it for it, _ in placed], ["iron_block"] * 4 + ["carved_pumpkin"])
        self._assert_t_shape([p for _, p in placed[:4]], placed[4][1])
        self.assertEqual(skill.verify_done(state, before), "")

    def test_crafts_from_36_iron_ingots_and_handles_instant_spawn(self):
        blocks = _flat_floor()
        blocks[(2, 64, 0)] = "crafting_table"
        world = OverworldTestWorld(blocks=blocks, items={
            "iron_ingot": 36, "carved_pumpkin": 1, "iron_pickaxe": 1,
            "shield": 1, "bucket": 1, "iron_helmet": 1,
        })
        world.instant_golem = True
        ex, state = world.session()
        skill = SummonIronGolem()
        drive(skill, ex, state)
        self.assertEqual(sum(1 for c in world.calls if c[0] == "craft" and c[1]["item"] == "iron_block"), 4)
        self.assertEqual(state.count("carved_pumpkin"), 0)
        self.assertEqual(skill.verify_done(state, {"carved_pumpkin": 1}), "")

    def test_carves_collects_and_uses_plain_pumpkin(self):
        for craft_shears in (False, True):
            with self.subTest(craft_shears=craft_shears):
                blocks = _flat_floor()
                if craft_shears:
                    blocks[(2, 64, 0)] = "crafting_table"
                    items = {"iron_block": 3, "iron_ingot": 11, "pumpkin": 1, "iron_pickaxe": 1,
                             "shield": 1, "bucket": 1, "iron_helmet": 1}
                else:
                    items = {"iron_block": 4, "shears": 1, "pumpkin": 1}
                world = OverworldTestWorld(blocks=blocks, items={**items, "stone_pickaxe": 1})
                world.instant_golem = True
                ex, state = world.session()
                skill = SummonIronGolem()
                drive(skill, ex, state)
                actions = [(op, args) for op, args in world.calls if op in {"craft", "place", "interact", "dig"}]
                crafts = ["shears", "iron_block"] if craft_shears else []
                self.assertEqual([args["item"] for op, args in actions if op == "craft"], crafts)
                self.assertEqual([op for op, _ in actions], ["craft"] * len(crafts) + [
                    "place", "interact", "dig", "place", "place", "place", "place", "place",
                ])
                placed = [(args["item"], tuple(args["pos"])) for op, args in actions if op == "place"]
                self.assertEqual([item for item, _ in placed], ["pumpkin"] + ["iron_block"] * 4 + ["carved_pumpkin"])
                carve_pos = list(placed[0][1])
                self.assertEqual(next(args for op, args in actions if op == "interact"),
                                 {"pos": carve_pos, "entity_id": None, "item": "shears"})
                self.assertEqual(next(args for op, args in actions if op == "dig"),
                                 {"pos": carve_pos, "collect": True})
                self._assert_t_shape([pos for _, pos in placed[1:5]], placed[-1][1])
                for item in ("iron_ingot", "iron_block", "pumpkin", "carved_pumpkin"):
                    self.assertEqual(state.count(item), 0)
                self.assertEqual(skill.verify_done(state, {}), "")

    def test_plain_pumpkin_cannot_spend_iron_reserved_for_blocks(self):
        world = OverworldTestWorld(items={"iron_block": 3, "iron_ingot": 10, "pumpkin": 1, "stone_pickaxe": 1})
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(SummonIronGolem(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_plain_pumpkin_requires_an_unobstructed_carving_site(self):
        blocks = {(0, 63, 0): "stone", (3, 63, 0): "stone"}
        blocks.update({(1, y, z): "stone" for y in (64, 65) for z in range(-1, 2)})
        world = OverworldTestWorld(blocks=blocks, items={"iron_block": 4, "shears": 1, "pumpkin": 1, "stone_pickaxe": 1})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(SummonIronGolem(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_plain_pumpkin_requires_observed_carving_before_dig(self):
        class UnconfirmedCarveWorld(OverworldTestWorld):
            def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
                receipt = super().interact(pos, entity_id, item, stop_on=stop_on)
                self.blocks[tuple(pos)] = "pumpkin"
                return receipt

        world = UnconfirmedCarveWorld(blocks=_flat_floor(), items={
            "iron_block": 4, "shears": 1, "pumpkin": 1, "stone_pickaxe": 1,
        })
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(SummonIronGolem(), ex, state)
        self.assertEqual(ex.acts, ["place", "interact"])

    def test_plain_pumpkin_requires_collection_before_building(self):
        class LostDropWorld(OverworldTestWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                return super().dig(pos, collect=False, stop_on=stop_on)

        world = LostDropWorld(blocks=_flat_floor(), items={"iron_block": 4, "shears": 1, "pumpkin": 1, "stone_pickaxe": 1})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "挖掘后未收回雕刻南瓜"):
            drive(SummonIronGolem(), ex, state)
        self.assertEqual(ex.acts, ["place", "interact", "dig"])

    def test_env_blocked_when_no_clear_t_shape(self):
        blocks = _flat_floor(-1, 1, -1, 1)
        for y in (64, 65):
            for x in range(-3, 4):
                for z in range(-3, 4):
                    if (x, z) != (0, 0):
                        blocks[(x, y, z)] = "stone"
        world = OverworldTestWorld(blocks=blocks, items={"iron_block": 4, "carved_pumpkin": 1, "stone_pickaxe": 1})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(SummonIronGolem(), ex, state)


class MakeSignGlowTests(unittest.TestCase):
    def test_refuses_a_blank_sign_without_matching_wood_or_a_carried_sign(self):
        blocks = _flat_floor()
        blocks[(1, 64, 0)] = "crafting_table"
        for items in (
            {"glow_ink_sac": 1},
            {"oak_planks": 2, "stick": 1, "glow_ink_sac": 1},
            {"oak_log": 1, "glow_ink_sac": 1},
        ):
            with self.subTest(items=items):
                world = OverworldTestWorld(blocks=blocks, items=items)
                ex, state = world.session()
                self.assertTrue(MakeSignGlow.blocked(state))
                with self.assertRaises(Replan):
                    drive(MakeSignGlow(), ex, state)
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.items, items)

    def test_startup_scan_unlocks_a_written_sign_without_wood(self):
        pos = (2, 64, 0)
        blocks = _flat_floor()
        blocks[pos] = "spruce_wall_sign"
        world = OverworldTestWorld(blocks=blocks, items={"glow_ink_sac": 1})
        world.written_signs.add(pos)
        ex, state = world.session()
        goal = "make_sign_glow"
        planner = CampaignPlanner(target_goal=goal, strategy="rule",
                                  ledger=(GOAL_MAP["prep_wood"], GOAL_MAP[goal]))
        config = LoopConfig(target_goal=goal, stop_on_goal=True,
                            max_steps=4, enable_monitor=False, idle_sleep_s=0)
        loop = MainLoop(world, state, ex, planner, config=config, log=lambda _: None)

        self.assertTrue(MakeSignGlow.blocked(state))
        self.assertEqual(loop.run().stop_reason, "goal_reached")
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual([args["pos"] for action, args in world.calls if action == "interact"], [list(pos)])
        self.assertEqual(state.count("glow_ink_sac"), 0)

    def test_removed_scanned_sign_is_not_interacted_with(self):
        pos = (2, 64, 0)
        world = OverworldTestWorld(blocks={pos: "oak_sign"}, items={"glow_ink_sac": 1})
        ex, state = world.session()
        memo_for(state).ingest_find_blocks(world.find_blocks(types=["oak_sign"]))
        self.assertEqual(MakeSignGlow.blocked(state), "")
        del world.blocks[pos]
        with self.assertRaises(Replan):
            drive(MakeSignGlow(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertTrue(MakeSignGlow.blocked(state))

    def test_existing_blank_sign_does_not_count_as_success(self):
        pos = (2, 64, 0)
        world = OverworldTestWorld(blocks={pos: "oak_sign"}, items={"glow_ink_sac": 1})
        ex, state = world.session()
        memo_for(state).ingest_find_blocks(world.find_blocks(types=["oak_sign"]))
        skill = MakeSignGlow()
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("glow_ink_sac"), 1)
        self.assertTrue(skill.verify_done(state, {"glow_ink_sac": 1}))


class AquaticAndTameTests(unittest.TestCase):
    def test_catch_fish_and_axolotl_and_env_blocked(self):
        for target, mob, bucket in (("fish", "cod", "cod_bucket"), ("axolotl", "axolotl", "axolotl_bucket")):
            world = OverworldTestWorld(
                blocks=_flat_floor(),
                items={"water_bucket": 1},
                entities=[{"id": 11, "name": mob, "type": "animal", "pos": [2.5, 64.0, 0.5]}],
            )
            world.st.update(is_day=True, time_of_day=6000)
            ex, state = world.session()
            skill = CatchAquaticMob(target=target)
            drive(skill, ex, state)
            self.assertEqual(state.count(bucket), 1)
            self.assertEqual(skill.verify_done(state, {bucket: 0}), "")

        empty = OverworldTestWorld(blocks=_flat_floor(), items={"water_bucket": 1})
        ex2, state2 = empty.session()
        with self.assertRaises(EnvBlocked):
            drive(CatchAquaticMob(target="fish"), ex2, state2)

    def test_fishing_crafts_bucket_only_after_live_shore_target_is_confirmed(self):
        cod = {"id": 11, "name": "cod", "type": "animal", "pos": [2.5, 64.0, 0.5], "health": 3}
        for situation in ("placed table", "portable table", "fish gone", "fish behind wall", "stale iron"):
            with self.subTest(situation=situation):
                blocks = {**_flat_floor(), (2, 64, 0): "water"}
                items = {"iron_ingot": 6, "iron_pickaxe": 1}
                if situation == "portable table":
                    items["crafting_table"] = 1
                else:
                    blocks[(0, 64, 2)] = "crafting_table"
                if situation == "fish behind wall":
                    blocks.update({(1, 64, 0): "stone", (1, 65, 0): "stone"})
                world = OverworldTestWorld(blocks=blocks, items=items, entities=[] if situation == "fish gone" else [cod])
                world.st["is_day"] = True
                ex, state = world.session()
                memo = memo_for(state)
                memo.ingest_find_blocks(world.find_blocks(types=["crafting_table"]))
                memo.record_objective_entities(state.world_scope(), [cod])
                skill = CatchAquaticMob(target="fish")
                self.assertTrue(skill.can_start(state))
                self.assertFalse(CatchAquaticMob(target="axolotl").can_start(state))
                if situation == "stale iron":
                    world.items["iron_ingot"] = 5
                if situation in ("fish gone", "fish behind wall", "stale iron"):
                    with self.assertRaises(Replan):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, [])
                    continue
                drive(skill, ex, state)
                if situation == "portable table":
                    self.assertEqual(ex.acts, ["place", "craft", "interact", "move_to", "interact"])
                else:
                    self.assertEqual(ex.acts, ["craft", "interact", "interact"])
                self.assertEqual(state.count("iron_ingot"), 3)
                self.assertEqual(state.count("cod_bucket"), 1)
                self.assertEqual(skill.verify_done(state, {"cod_bucket": 0}), "")

    def test_tame_wolf_and_cat_and_env_blocked(self):
        wolf_w = OverworldTestWorld(
            blocks=_flat_floor(), items={"bone": 4},
            entities=[{"id": 21, "name": "wolf", "type": "animal", "pos": [2.5, 64.0, 0.5], "tamed": False}],
        )
        wolf_w.tame_after_feeds = 2
        ex, state = wolf_w.session()
        skill = TameAnimal()
        drive(skill, ex, state)
        self.assertEqual(sum(1 for c in wolf_w.calls if c[0] == "interact" and c[1]["item"] == "bone"), 2)
        self.assertEqual(skill.verify_done(state, {"bone": 4}), "")

        cat_w = OverworldTestWorld(
            blocks=_flat_floor(), items={"cod": 2},
            entities=[{"id": 22, "name": "cat", "type": "animal", "pos": [2.5, 64.0, 0.5], "tamed": False}],
        )
        ex_c, state_c = cat_w.session()
        skill_c = TameAnimal()
        drive(skill_c, ex_c, state_c)
        self.assertEqual(skill_c.verify_done(state_c, {"cod": 2}), "")

        empty = OverworldTestWorld(blocks=_flat_floor(), items={"bone": 2})
        ex_e, state_e = empty.session()
        with self.assertRaises(EnvBlocked):
            drive(TameAnimal(), ex_e, state_e)


class HarvestHoneyAndWaxTests(unittest.TestCase):
    def _plan_wax_on(self, state):
        planner = RulePlanner(ledger=(GOAL_MAP["prep_wood"], GOAL_MAP["wax_on"]))
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        return skill

    def test_wax_on_dispatch_requires_shears_honeycomb_or_surplus_iron(self):
        for supply, expected in (
            ({"honeycomb": 1}, "harvest_honey_wax"),
            ({"shears": 1}, "harvest_honey_wax"),
            ({"iron_ingot": 5}, "harvest_honey_wax"),
            ({"iron_ingot": 4}, "smelt_iron"),
            ({"iron_ingot": 2}, "smelt_iron"),
            ({"iron_ingot": 1}, "smelt_iron"),
        ):
            with self.subTest(supply=supply):
                items = {"stone_pickaxe": 1, "raw_iron": 2, "furnace": 1, "coal": 1, **supply}
                _, state = OverworldTestWorld(items=items).session()
                if "honeycomb" not in supply:
                    memo_for(state).record_landmark("bee_nest", (10, 66, 0))
                skill = self._plan_wax_on(state)
                self.assertEqual(skill.name, expected)
                if expected == "harvest_honey_wax":
                    self.assertEqual(skill.args["mode"], "wax_on")

    def test_rule_wax_on_keeps_iron_if_no_reachable_full_nest(self):
        for nest, level, reason in (
            ((40, 66, 0), None, "短坡、短沟对岸或可挖短障"),
            ((10, 66, 0), 4, "蜂巢尚未蓄满"),
            ((10, 70, 0), 5, "目标附近无安全站位"),
        ):
            with self.subTest(nest=nest, level=level):
                blocks = _flat_floor()
                if level is not None:
                    blocks[nest] = "bee_nest"
                world = OverworldTestWorld(
                    blocks=blocks, items={"stone_pickaxe": 1, "iron_ingot": 5},
                    honey_levels={} if level is None else {nest: level},
                )
                if level is None:
                    world.fail_move_to = ApiError("path_not_found", "无路可到蜂巢地标")
                ex, state = world.session()
                memo_for(state).record_landmark("bee_nest", nest)
                skill = self._plan_wax_on(state)
                self.assertEqual(skill.name, "harvest_honey_wax")
                with self.assertRaisesRegex(EnvBlocked, reason):
                    drive(skill, ex, state)
                self.assertEqual((state.count("iron_ingot"), state.count("shears")), (5, 0))
                self.assertNotIn("craft", ex.acts)

    def test_rule_wax_on_crafts_shears_only_if_nest_is_still_full_after_travel(self):
        nest, copper = (10, 65, 0), (10, 64, 2)
        for still_full in (True, False):
            with self.subTest(still_full=still_full):
                world = OverworldTestWorld(
                    blocks=_flat_floor(x1=14) | {nest: "bee_nest", copper: "copper_block"},
                    items={"stone_pickaxe": 1, "iron_ingot": 5, "campfire": 1},
                    honey_levels={nest: 5},
                )
                ex, state = world.session()
                memo_for(state).record_landmark("bee_nest", nest)
                skill = self._plan_wax_on(state)
                self.assertEqual(skill.name, "harvest_honey_wax")
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(ex.acts, ["move_to"])
                if not still_full:
                    world.honey_levels[nest] = 4
                    with self.assertRaisesRegex(EnvBlocked, "合剪刀前未确认满巢"):
                        drive(skill, ex, state)
                    self.assertEqual((state.count("iron_ingot"), state.count("shears")), (5, 0))
                    self.assertNotIn("craft", ex.acts)
                else:
                    drive(skill, ex, state)
                    self.assertEqual((state.count("iron_ingot"), state.count("shears")), (3, 1))
                    self.assertEqual(world.blocks[copper], "waxed_copper_block")

    def test_unripe_nest_blocks_both_modes_without_moving_and_retries_after_cooldown(self):
        nest = (10, 65, 0)
        for mode in ("honey", "wax_on"):
            with self.subTest(mode=mode):
                blocks = _flat_floor(x1=16)
                blocks[nest] = "bee_nest"
                world = OverworldTestWorld(
                    blocks=blocks, items={"campfire": 1, "glass_bottle": 1, "shears": 1},
                    scan_honey_levels={nest: "0"},
                )
                ex, state = world.session()
                skill = HarvestHoneyAndWax(mode=mode)
                with self.assertRaisesRegex(EnvBlocked, "蜂巢尚未蓄满") as blocked:
                    drive(skill, ex, state)
                self.assertFalse(any(op in ("move_to", "place", "interact") for op, _ in world.calls))
                self.assertIn(nest, memo_for(state).landmarks("bee_nest", dimension="overworld"))

                now = 100.0
                planner = RulePlanner(clock=lambda: now)
                planner.record_environment_block(skill, blocked.exception, state)
                now += 59.0
                planner.refresh_environment_blocks(state)
                self.assertIsNotNone(planner.environment_block(skill.goal))
                now += 1.0
                planner.refresh_environment_blocks(state)
                self.assertIsNone(planner.environment_block(skill.goal))

    def test_harvest_skips_nearer_unripe_nest_and_uses_full_hive(self):
        near, full, copper = (8, 65, 0), (17, 65, 0), (17, 64, 2)
        for mode, tool, levels, scan_levels in (
            ("honey", "glass_bottle", {}, {near: "0", full: "5"}),
            ("wax_on", "shears", {near: 0, full: 5}, {near: "5"}),
        ):
            with self.subTest(mode=mode):
                blocks = _flat_floor(x1=22)
                blocks.update({near: "bee_nest", full: "beehive", copper: "copper_block"})
                world = OverworldTestWorld(
                    blocks=blocks, items={"campfire": 1, tool: 1},
                    honey_levels=levels, scan_honey_levels=scan_levels,
                )
                ex, state = world.session()
                drive(HarvestHoneyAndWax(mode=mode), ex, state)
                first_move = next(args["pos"] for op, args in world.calls if op == "move_to")
                self.assertLess(abs(first_move[0] - (full[0] + 0.5)), 4)
                targets = [args["pos"] for op, args in world.calls if op == "interact" and args["item"] == tool]
                self.assertEqual(targets, [list(full)])
                if mode == "honey":
                    self.assertEqual(state.count("honey_bottle"), 1)
                else:
                    self.assertEqual(world.blocks[copper], "waxed_copper_block")

    def test_wax_on_reaches_full_nest_at_scan_edge_via_farther_stance(self):
        nest, copper = (31, 65, 0), (34, 64, 0)
        # The path is one block below the nest's candidate stance band until x=33.
        blocks = _flat_floor(x0=1, x1=32, z0=0, z1=0, y=62)
        blocks.update({
            (-1, 63, 0): "stone", (0, 63, 0): "stone", (33, 63, 0): "stone",
            (31, 64, 0): "campfire", nest: "bee_nest", copper: "copper_block",
        })
        world = OverworldTestWorld(
            pos=(0.0, 64.0, 0.5), blocks=blocks, items={"shears": 1}, honey_levels={nest: 5},
        )
        ex, state = world.session()

        drive(HarvestHoneyAndWax(mode="wax_on", radius=32), ex, state)

        self.assertEqual(tuple(state.pos), (33.5, 64.0, 0.5))
        self.assertEqual(world.blocks[copper], "waxed_copper_block")

    def test_approach_does_not_expand_past_local_move_cap(self):
        nest = (62, 65, 0)
        world = OverworldTestWorld(
            pos=(0.0, 64.0, 0.5), blocks={(0, 63, 0): "stone", (64, 63, 0): "stone", nest: "bee_nest"},
        )
        ex, state = world.session()

        with self.assertRaisesRegex(t2.LocalMoveMiss, "目标超出局部移动范围 64 格"):
            drive(t2._approach(ex, state, nest, max_distance=64, is_block=True), ex, state)

        self.assertNotIn("move_to", ex.acts)

    def test_wax_on_shears_nest_through_ground_cover(self):
        nest, copper = (3, 64, 0), (5, 64, 1)
        blocks = _flat_floor()
        # The overhang and campfire block the vertical faces; every side ray crosses ground cover.
        blocks.update({
            nest: "bee_nest", copper: "copper_block",
            (3, 65, 0): "birch_log", (3, 63, 0): "campfire",
            (2, 64, 0): "leaf_litter", (3, 64, -1): "wildflowers",
            (4, 64, 0): "short_grass", (3, 64, 1): "leaf_litter",
        })
        for start_x, needs_move in ((0.5, False), (-3.5, True)):
            with self.subTest(start_x=start_x):
                world = OverworldTestWorld(
                    pos=(start_x, 64.0, 0.5), blocks=blocks,
                    items={"shears": 1}, honey_levels={nest: 5},
                )
                ex, state = world.session()
                drive(HarvestHoneyAndWax(mode="wax_on"), ex, state)
                shear_index = world.calls.index(
                    ("interact", {"pos": list(nest), "entity_id": None, "item": "shears"})
                )
                self.assertEqual(any(op == "move_to" for op, _ in world.calls[:shear_index]), needs_move)
                self.assertEqual(state.count("honeycomb"), 2)
                self.assertEqual(world.blocks[copper], "waxed_copper_block")

    def test_honey_steps_aside_to_place_campfire_beneath_nest_before_interacting(self):
        blocks = _flat_floor()
        blocks[(2, 66, 0)] = "bee_nest"
        world = OverworldTestWorld(pos=(2.5, 64.0, 0.5), blocks=blocks, items={"campfire": 1, "glass_bottle": 1},
                                   honey_levels={(2, 66, 0): 5})
        ex, state = world.session()
        skill = HarvestHoneyAndWax(mode="honey")
        drive(skill, ex, state)
        ops = [(c[0], c[1].get("item"), c[1].get("pos")) for c in world.calls if c[0] in ("place", "interact")]
        self.assertEqual(len(ops), 2)
        self.assertEqual(ops[0], ("place", "campfire", [2, 64, 0]))
        self.assertEqual(ops[1], ("interact", "glass_bottle", [2, 66, 0]))
        self.assertEqual(skill.verify_done(state), "")

    def test_wax_on_clears_only_leaves_and_places_five_below_nest(self):
        nest, leaf, fire, log, copper = (2, 69, 0), (2, 65, 0), (2, 64, 0), (2, 63, 0), (4, 64, 1)
        blocks = _flat_floor() | {
            (1, 64, 0): "stone", nest: "bee_nest", leaf: "birch_leaves",
            fire: "birch_leaves", log: "birch_log", copper: "copper_block",
        }
        world = OverworldTestWorld(pos=(1.5, 65.0, 0.5), blocks=blocks, honey_levels={nest: 5},
                                   items={"campfire": 1, "shears": 1})
        ex, state = world.session()
        drive(HarvestHoneyAndWax(mode="wax_on"), ex, state)
        ops = [(op, args.get("item"), args["pos"]) for op, args in world.calls
               if op in ("dig", "place", "interact")]
        self.assertEqual(ops, [
            ("dig", None, list(fire)), ("dig", None, list(leaf)),
            ("place", "campfire", list(fire)), ("interact", "shears", list(nest)),
            ("interact", "honeycomb", list(copper)),
        ])
        self.assertEqual(world.blocks[log], "birch_log")
        self.assertEqual(world.blocks[copper], "waxed_copper_block")

    def test_campfire_replaces_shallow_dirt_directly_beneath_nest(self):
        nest, fire, floor = (0, 72, 0), (0, 71, 0), (0, 70, 0)
        world = OverworldTestWorld(
            pos=(1.5, 71.0, 0.5),
            blocks=_flat_floor(y=70) | {nest: "bee_nest", fire: "dirt"},
            items={"campfire": 1},
        )
        ex, state = world.session()

        drive(t2._ensure_campfire_under_nest(ex, state, nest), ex, state)

        self.assertEqual([(op, args["pos"]) for op, args in world.calls if op in ("dig", "place")],
                         [("dig", list(fire)), ("place", list(fire))])
        self.assertEqual(world.blocks[floor], "stone")
        self.assertEqual(world.blocks[fire], "campfire")

    def test_honey_clears_leaves_and_two_soil_layers_before_harvest(self):
        nest, leaves, upper, fire = (0, 72, 0), (0, 71, 0), (0, 70, 0), (0, 69, 0)
        world = OverworldTestWorld(
            pos=(1.5, 70.0, 0.5),
            blocks=_flat_floor(y=69) | {
                nest: "bee_nest", leaves: "birch_leaves", upper: "gravel",
                fire: "dirt", (0, 68, 0): "stone",
            },
            items={"campfire": 1, "glass_bottle": 1}, honey_levels={nest: 5},
        )
        ex, state = world.session()

        drive(HarvestHoneyAndWax(mode="honey"), ex, state)

        actions = [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "place", "interact")]
        dug = [pos for act, pos in actions if act == "dig"]
        self.assertCountEqual(dug, [leaves, upper, fire])
        self.assertLess(dug.index(upper), dug.index(fire))  # Don't undermine gravel.
        self.assertEqual(actions[-2:], [("place", fire), ("interact", nest)])
        self.assertNotIn(leaves, world.blocks)
        self.assertNotIn(upper, world.blocks)
        self.assertEqual(state.count("honey_bottle"), 1)

    def test_campfire_raises_one_or_two_blocks_for_high_nest(self):
        nest, fire = (0, 75, 0), (0, 70, 0)
        for ground_y, materials, pad_item in (
            (68, {"cobblestone": 2}, "cobblestone"),
            (67, {"cobblestone": 2}, "cobblestone"),
            (68, {"bamboo_planks": 2}, "bamboo_planks"),
        ):
            with self.subTest(ground_y=ground_y, materials=materials):
                blocks = _flat_floor(y=69)
                del blocks[(0, 69, 0)]
                blocks.update({nest: "bee_nest", (0, ground_y, 0): "grass_block"})
                world = OverworldTestWorld(
                    pos=(1.5, 70.0, 0.5), blocks=blocks, items={"campfire": 1, **materials},
                )
                ex, state = world.session()

                drive(t2._ensure_campfire_under_nest(ex, state, nest), ex, state)

                pads = [(0, y, 0) for y in range(ground_y + 1, fire[1])]
                self.assertEqual([(args["item"], tuple(args["pos"])) for op, args in world.calls if op == "place"],
                                 [(pad_item, pos) for pos in pads] + [("campfire", fire)])
                self.assertEqual(world.blocks[(0, ground_y, 0)], "grass_block")
                self.assertTrue(all((0, y, 0) not in world.blocks for y in range(fire[1] + 1, nest[1])))

    def test_campfire_rejects_unsafe_excavation_and_short_pillar_supplies(self):
        nest = (0, 75, 0)
        for column, items in (
            ({74: "dirt", 73: "water"}, {}),
            ({74: "dirt", 73: "mud", 72: "dirt", 71: "stone"}, {}),
            ({68: "grass_block"}, {"cobblestone": 1}),
            ({69: "birch_leaves", 67: "grass_block"}, {"cobblestone": 1, "gravel": 16}),
            ({68: "grass_block"}, {"sand": 16}),
        ):
            with self.subTest(column=column, items=items):
                blocks = {(x, 69, z): "stone" for x, z in ((1, 0), (1, 1))}
                blocks.update({(0, y, 0): block for y, block in column.items()})
                blocks[nest] = "bee_nest"
                world = OverworldTestWorld(
                    pos=(1.5, 70.0, 0.5), blocks=blocks, items={"campfire": 1, **items},
                )
                ex, state = world.session()

                with self.assertRaises(EnvBlocked) as blocked:
                    drive(t2._ensure_campfire_under_nest(ex, state, nest), ex, state)
                self.assertEqual(blocked.exception.wake_on, "cooldown")

                self.assertFalse(any(op in ("dig", "place") for op, _ in world.calls))

    def test_honey_cools_only_the_blocked_nest_and_retries_after_600s(self):
        blocked, other, sideways = (2, 67, 0), (3, 66, 1), (3, 64, 0)
        logs = {(2, y, 0): "oak_log" for y in (64, 65, 66)}
        blocks = _flat_floor() | logs | {blocked: "bee_nest", sideways: "campfire"}
        world = OverworldTestWorld(blocks=blocks, items={"campfire": 2, "glass_bottle": 2},
                                   honey_levels={blocked: 5})
        ex, state = world.session()
        now = 100.0
        memo = WorldResourceMemo(clock=lambda: now)
        with patch.object(t2, "memo_for", return_value=memo):
            with self.assertRaisesRegex(EnvBlocked, "缺少安全营火位置") as failed:
                drive(HarvestHoneyAndWax(mode="honey"), ex, state)
            self.assertEqual(failed.exception.wake_on, "cooldown")
            self.assertFalse(any(op in ("dig", "place", "interact") for op, _ in world.calls))
            self.assertTrue(logs.items() <= world.blocks.items())
            with self.assertRaisesRegex(EnvBlocked, "营火位置仍在冷却"):
                drive(HarvestHoneyAndWax(mode="honey"), ex, state)
            self.assertFalse(any(op in ("move_to", "dig", "place", "interact") for op, _ in world.calls))

            for log in logs:
                del world.blocks[log]
            world.blocks[other] = "beehive"
            world.honey_levels[other] = 5
            world.invalidate_block_cache(full=True)
            now += 599.0
            drive(HarvestHoneyAndWax(mode="honey"), ex, state)
            self.assertEqual([args["pos"] for op, args in world.calls if op == "interact"], [list(other)])

            now += 1.0
            drive(HarvestHoneyAndWax(mode="honey"), ex, state)
            self.assertEqual([args["pos"] for op, args in world.calls if op == "interact"],
                             [list(other), list(blocked)])

    def test_honey_env_blocked_without_nest(self):
        no_nest = OverworldTestWorld(blocks=_flat_floor(), items={"campfire": 1, "glass_bottle": 1})
        ex2, state2 = no_nest.session()
        with self.assertRaises(EnvBlocked):
            drive(HarvestHoneyAndWax(mode="honey"), ex2, state2)

    def test_wax_on_existing_and_from_bag_and_wax_off(self):
        blocks = _flat_floor()
        blocks[(2, 64, 0)] = "copper_block"
        w1 = OverworldTestWorld(blocks=blocks, items={"honeycomb": 1})
        ex1, st1 = w1.session()
        s1 = HarvestHoneyAndWax(mode="wax_on")
        drive(s1, ex1, st1)
        self.assertEqual(w1.blocks[(2, 64, 0)], "waxed_copper_block")
        self.assertEqual(s1.verify_done(st1), "")

        w2 = OverworldTestWorld(blocks=_flat_floor(), items={"copper_block": 1, "honeycomb": 1})
        ex2, st2 = w2.session()
        s2 = HarvestHoneyAndWax(mode="wax_on")
        drive(s2, ex2, st2)
        self.assertTrue(any(c[0] == "place" and c[1]["item"] == "copper_block" for c in w2.calls))
        self.assertEqual(s2.verify_done(st2), "")

        blocks3 = _flat_floor()
        blocks3[(2, 64, 0)] = "waxed_copper_block"
        w3 = OverworldTestWorld(blocks=blocks3, items={"iron_axe": 1})
        ex3, st3 = w3.session()
        s3 = HarvestHoneyAndWax(mode="wax_off")
        drive(s3, ex3, st3)
        self.assertEqual(w3.blocks[(2, 64, 0)], "copper_block")
        self.assertEqual(s3.verify_done(st3), "")


class BiomeQuickActionTests(unittest.TestCase):
    def test_avoid_vibration_happy_path_and_cleanup_on_error_and_abort(self):
        blocks = _flat_floor()
        blocks[(3, 64, 2)] = "sculk_sensor"
        w = OverworldTestWorld(blocks=blocks, items={"stone_pickaxe": 1})
        ex, st = w.session()
        s = BiomeQuickAction(action="avoid_vibration")
        drive(s, ex, st)
        postures = [c[1]["sneak"] for c in w.calls if c[0] == "posture"]
        self.assertEqual(postures, [True, False])
        self.assertFalse(w.st["sneaking"])
        self.assertEqual(s.verify_done(st), "")

        # move_to raises -> finally MUST clear sneak
        w_err = OverworldTestWorld(blocks=dict(blocks), items={"stone_pickaxe": 1})
        w_err.fail_move_to = ApiError("stalled", "stuck")
        ex_e, st_e = w_err.session()
        with self.assertRaises(Replan):
            drive(BiomeQuickAction(action="avoid_vibration"), ex_e, st_e)
        self.assertFalse(w_err.st["sneaking"])
        self.assertEqual([c[1]["sneak"] for c in w_err.calls if c[0] == "posture"], [True, False])

        # abort() mid-sneak -> finally MUST clear sneak
        w_ab = OverworldTestWorld(blocks=dict(blocks), items={"stone_pickaxe": 1})
        ex_a, st_a = w_ab.session()
        s_ab = BiomeQuickAction(action="avoid_vibration")
        self.assertFalse(s_ab.step(ex_a, st_a))
        self.assertTrue(w_ab.st["sneaking"])
        s_ab.abort()
        self.assertFalse(w_ab.st["sneaking"])
        self.assertEqual([c[1]["sneak"] for c in w_ab.calls if c[0] == "posture"], [True, False])

    def test_brush_armadillo(self):
        w = OverworldTestWorld(
            blocks=_flat_floor(), items={"brush": 1},
            entities=[{"id": 31, "name": "armadillo", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex, st = w.session()
        s = BiomeQuickAction(action="brush_armadillo")
        drive(s, ex, st)
        self.assertEqual(st.count("armadillo_scute"), 1)
        self.assertEqual(s.verify_done(st), "")

        with self.assertRaises(EnvBlocked):
            ex2, st2 = OverworldTestWorld(blocks=_flat_floor(), items={"brush": 1}).session()
            drive(BiomeQuickAction(action="brush_armadillo"), ex2, st2)

    def test_brush_armadillo_keeps_materials_without_reachable_target(self):
        items = {"copper_ingot": 1, "feather": 1, "oak_planks": 2}
        blocks = _flat_floor(x1=1)
        blocks[(1, 64, 0)] = "crafting_table"
        unreachable = {"id": 31, "name": "armadillo", "type": "animal", "pos": [7.5, 64.0, 0.5]}
        for entities in ([], [unreachable]):
            with self.subTest(entities=entities):
                w = OverworldTestWorld(blocks=blocks, items=items, entities=entities)
                ex, st = w.session()
                with self.assertRaises(EnvBlocked) as ctx:
                    drive(BiomeQuickAction(action="brush_armadillo"), ex, st)
                self.assertEqual(ctx.exception.missing_predicate, "visible_entity:armadillo")
                self.assertNotIn("craft", ex.acts)
                self.assertEqual(w.items, items)

    def test_brush_armadillo_confirms_delayed_brush_without_recrafting(self):
        class DelayedBrushWorld(OverworldTestWorld):
            hide_brush_once = False

            def craft(self, item, count=1, *, stop_on=None):
                receipt = super().craft(item, count, stop_on=stop_on)
                if item == "brush":
                    self.hide_brush_once = True
                    receipt["gained"] = 0
                return receipt

            def inventory(self, timeout=10):
                inventory = super().inventory(timeout)
                if self.hide_brush_once:
                    self.hide_brush_once = False
                    # First post-craft read shows the spent inputs but not the output slot.
                    inventory["items"] = [s for s in inventory["items"] if s["name"] != "brush"]
                return inventory

        blocks = _flat_floor()
        blocks[(1, 64, 1)] = "crafting_table"
        w = DelayedBrushWorld(
            blocks=blocks, items={"copper_ingot": 2, "feather": 2, "stick": 2},
            entities=[{"id": 31, "name": "armadillo", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex, st = w.session()
        skill = BiomeQuickAction(action="brush_armadillo")
        with patch("mcagent.skills.recipes.time.sleep"):
            drive(skill, ex, st)
        self.assertEqual(ex.acts.count("craft"), 1)
        self.assertEqual(st.count("brush"), 1)
        self.assertEqual(st.count("armadillo_scute"), 1)
        self.assertEqual(skill.verify_done(st), "")

    def test_powder_snow_equips_leather_boots_before_stepping(self):
        blocks = _flat_floor()
        blocks[(2, 63, 0)] = "powder_snow"
        w = OverworldTestWorld(blocks=blocks, items={"leather_boots": 1})
        ex, st = w.session()
        s = BiomeQuickAction(action="powder_snow")
        drive(s, ex, st)
        acts = [c[0] for c in w.calls if c[0] in ("equip", "move_to")]
        self.assertEqual(acts[0], "equip")
        self.assertEqual(acts[-1], "move_to")
        self.assertEqual(w.armor.get("feet", {}).get("name"), "leather_boots")
        self.assertEqual(s.verify_done(st), "")

        with self.assertRaises(EnvBlocked):
            ex2, st2 = OverworldTestWorld(blocks=_flat_floor(), items={"leather_boots": 1}).session()
            drive(BiomeQuickAction(action="powder_snow"), ex2, st2)

    def test_powder_snow_cached_step_suspends_without_another_native_move(self):
        blocks = _flat_floor()
        blocks[(2, 63, 0)] = "powder_snow"
        w = OverworldTestWorld(blocks=blocks, items={"leather_boots": 1})
        ex, st = w.session()
        w.fail_move_to = ApiError("stalled", "stalled_early")
        with self.assertRaisesRegex(Replan, "stalled_early"):
            ex.move_to(pos=[2.5, 64.0, 0.5], rng=1, retries=0)
        w.fail_move_to = None
        w.calls.clear()
        with self.assertRaises(EnvBlocked) as caught:
            drive(BiomeQuickAction(action="powder_snow"), ex, st)
        self.assertEqual(caught.exception.missing_predicate, "reachable:powder_snow")
        self.assertEqual([op for op, _ in w.calls if op in ("equip", "move_to", "dig", "place")], ["equip"])

    def test_crafting_switches_to_the_next_observed_table_after_stall(self):
        first, second = (6, 64, 0), (10, 64, 0)
        blocks = {**_flat_floor(x1=10), first: "crafting_table", second: "crafting_table"}
        w = OverworldTestWorld(blocks=blocks, items={"leather": 4})
        ex, st = w.session()
        native = w.move_to

        def move(*args, **kwargs):
            if tuple(kwargs["pos"]) == first:
                raise ApiError("stalled", "stalled_early")
            kwargs["pos"] = [9.5, 64.0, 1.5]
            return native(*args, **kwargs)

        with patch.object(w, "move_to", side_effect=move):
            records = drive(t2._craft_with_table(ex, st, "leather_boots", "未确认皮革靴"), ex)
        self.assertEqual([tuple(r["pos"]) for r in records if r["op"] == "move_to"], [first, second])
        self.assertEqual(ex.acts, ["move_to", "move_to", "craft"])
        self.assertTrue(memo_for(st).is_blocked(first, category="station"))
        self.assertEqual(st.count("leather_boots"), 1)

    def test_dried_ghast(self):
        blocks = _flat_floor()
        blocks[(2, 63, 0)] = "water"
        w = OverworldTestWorld(blocks=blocks, items={"dried_ghast": 1})
        ex, st = w.session()
        s = BiomeQuickAction(action="dried_ghast")
        drive(s, ex, st)
        places = [c[1] for c in w.calls if c[0] == "place" and c[1]["item"] == "dried_ghast"]
        self.assertEqual(len(places), 1)
        self.assertEqual(s.verify_done(st), "")

        with self.assertRaises(EnvBlocked):
            ex2, st2 = OverworldTestWorld(blocks=_flat_floor(), items={"dried_ghast": 1}).session()
            drive(BiomeQuickAction(action="dried_ghast"), ex2, st2)

    def test_crossbow_pillager(self):
        blocks = _flat_floor(-4, 20, -4, 4)
        pillager = {"id": 41, "name": "pillager", "type": "hostile", "pos": [15.5, 64.0, 0.5]}
        w = OverworldTestWorld(blocks=blocks, items={"crossbow": 1, "arrow": 4}, entities=[pillager])
        ex, st = w.session()
        s = BiomeQuickAction(action="crossbow_pillager")
        drive(s, ex, st)
        shoots = [c[1] for c in w.calls if c[0] == "shoot"]
        self.assertEqual(len(shoots), 1)
        self.assertEqual(shoots[0]["weapon"], "crossbow")
        self.assertEqual(s.verify_done(st), "")

        with self.assertRaises(EnvBlocked):
            ex2, st2 = OverworldTestWorld(blocks=_flat_floor(), items={"crossbow": 1, "arrow": 4}).session()
            drive(BiomeQuickAction(action="crossbow_pillager"), ex2, st2)


class BiomePrepAndLandmarkTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()

    def tearDown(self):
        reset_all_world_memos()

    def test_catch_axolotl_fills_empty_bucket_from_water_and_navigates_lush_caves(self):
        blocks = _flat_floor(-4, 46, -4, 4)
        blocks[(42, 63, 0)] = "water"
        w = OverworldTestWorld(
            blocks=blocks,
            items={"bucket": 1},
            entities=[{"id": 51, "name": "axolotl", "type": "animal", "pos": [41.5, 64.0, 0.5]}],
        )
        ex, st = w.session()
        memo_for(st).record_biome("lush_caves", pos=[40, 64, 0], dimension="overworld")
        skill = CatchAquaticMob(target="axolotl", radius=24)
        drive(skill, ex, st)
        interacts = [c[1] for c in w.calls if c[0] == "interact"]
        self.assertEqual([it["item"] for it in interacts], ["bucket", "water_bucket"])
        self.assertEqual(st.count("axolotl_bucket"), 1)
        self.assertEqual(skill.verify_done(st, {"axolotl_bucket": 0}), "")

        no_water = OverworldTestWorld(
            blocks=_flat_floor(),
            items={"bucket": 1},
            entities=[{"id": 52, "name": "axolotl", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex2, st2 = no_water.session()
        with self.assertRaises(EnvBlocked):
            drive(CatchAquaticMob(target="axolotl"), ex2, st2)

    def test_honey_crafts_campfire_and_glass_bottle_via_bee_nest_landmark(self):
        blocks = _flat_floor(-4, 46, -4, 4)
        blocks[(2, 64, 0)] = "crafting_table"
        blocks[(41, 64, 1)] = "crafting_table"
        blocks[(42, 66, 0)] = "bee_nest"
        w = OverworldTestWorld(blocks=blocks, items={"oak_log": 4, "coal": 1, "glass": 3},
                               honey_levels={(42, 66, 0): 5})
        ex, st = w.session()
        memo_for(st).record_landmark("bee_nest", [40, 64, 0], dimension="overworld")
        skill = HarvestHoneyAndWax(mode="honey", radius=24)
        drive(skill, ex, st)
        crafted = [c[1]["item"] for c in w.calls if c[0] == "craft"]
        self.assertIn("glass_bottle", crafted)
        self.assertIn("campfire", crafted)
        ops = [(c[0], c[1].get("item"), c[1].get("pos")) for c in w.calls if c[0] in ("place", "interact")]
        self.assertEqual(ops[0], ("place", "campfire", [42, 64, 0]))
        self.assertEqual(ops[1], ("interact", "glass_bottle", [42, 66, 0]))
        self.assertEqual(st.count("honey_bottle"), 1)
        self.assertEqual(skill.verify_done(st), "")

    def test_wax_on_shears_honeycomb_with_campfire_via_landmark_and_records_waxed_copper(self):
        blocks = _flat_floor(-4, 46, -4, 4)
        blocks[(42, 66, 0)] = "bee_nest"
        w = OverworldTestWorld(blocks=blocks, items={"shears": 1, "campfire": 1, "copper_block": 1},
                               honey_levels={(42, 66, 0): 5})
        ex, st = w.session()
        memo_for(st).record_landmark("bee_nest", [40, 64, 0], dimension="overworld")
        skill = HarvestHoneyAndWax(mode="wax_on", radius=24)
        drive(skill, ex, st)
        ops = [(c[0], c[1].get("item")) for c in w.calls if c[0] in ("place", "interact")]
        self.assertEqual(ops, [
            ("place", "campfire"),
            ("interact", "shears"),
            ("place", "copper_block"),
            ("interact", "honeycomb"),
        ])
        self.assertTrue(memo_for(st).has_landmark("waxed_copper", dimension="overworld"))
        self.assertEqual(skill.verify_done(st), "")

    def test_wax_on_mines_smelts_copper_ore_and_crafts_copper_block(self):
        blocks = _flat_floor()
        blocks[(2, 64, 0)] = "furnace"
        blocks[(2, 64, 1)] = "crafting_table"
        blocks[(3, 64, 0)] = "copper_ore"
        blocks[(3, 64, 1)] = "copper_ore"
        blocks[(3, 64, 2)] = "copper_ore"
        w = OverworldTestWorld(blocks=blocks, items={"honeycomb": 1, "stone_pickaxe": 1, "coal": 2})
        ex, st = w.session()
        skill = HarvestHoneyAndWax(mode="wax_on")
        drive(skill, ex, st)
        self.assertEqual(sum(1 for c in w.calls if c[0] == "dig"), 3)
        self.assertTrue(any(c[0] == "window_act" for c in w.calls))
        self.assertTrue(any(c[0] == "craft" and c[1]["item"] == "copper_block" for c in w.calls))
        self.assertTrue(any(v == "waxed_copper_block" for v in w.blocks.values()))
        self.assertEqual(skill.verify_done(st), "")

    def test_wax_off_crafts_wooden_axe_and_navigates_to_waxed_copper_landmark(self):
        blocks = _flat_floor(-4, 46, -4, 4)
        blocks[(2, 64, 0)] = "crafting_table"
        blocks[(42, 64, 0)] = "waxed_copper_block"
        w = OverworldTestWorld(blocks=blocks, items={"oak_log": 2})
        ex, st = w.session()
        memo_for(st).record_landmark("waxed_copper", [40, 64, 0], dimension="overworld")
        skill = HarvestHoneyAndWax(mode="wax_off", radius=24)
        drive(skill, ex, st)
        self.assertTrue(any(c[0] == "craft" and c[1]["item"] == "wooden_axe" for c in w.calls))
        self.assertEqual(w.blocks[(42, 64, 0)], "copper_block")
        self.assertEqual(skill.verify_done(st), "")

    def test_brush_armadillo_crafts_brush_from_copper_feather_stick(self):
        blocks = _flat_floor()
        blocks[(2, 64, 0)] = "crafting_table"
        w = OverworldTestWorld(
            blocks=blocks,
            items={"copper_ingot": 1, "feather": 1, "stick": 1},
            entities=[{"id": 61, "name": "armadillo", "type": "animal", "pos": [2.5, 64.0, 1.5]}],
        )
        ex, st = w.session()
        skill = BiomeQuickAction(action="brush_armadillo")
        drive(skill, ex, st)
        self.assertTrue(any(c[0] == "craft" and c[1]["item"] == "brush" for c in w.calls))
        self.assertEqual(st.count("armadillo_scute"), 1)
        self.assertEqual(skill.verify_done(st), "")

    def test_powder_snow_crafts_leather_boots_from_four_leather_and_equips(self):
        blocks = _flat_floor()
        blocks[(2, 64, 1)] = "crafting_table"
        blocks[(2, 63, 0)] = "powder_snow"
        w = OverworldTestWorld(blocks=blocks, items={"leather": 4})
        ex, st = w.session()
        skill = BiomeQuickAction(action="powder_snow")
        drive(skill, ex, st)
        ops = [c[0] for c in w.calls if c[0] in ("craft", "equip", "move_to")]
        self.assertEqual(ops[0], "craft")
        self.assertEqual(ops[1], "equip")
        self.assertEqual(ops[-1], "move_to")
        self.assertEqual(w.armor.get("feet", {}).get("name"), "leather_boots")
        self.assertEqual(skill.verify_done(st), "")

    def test_dried_ghast_nether_harvest_and_dimension_guard(self):
        blocks = _flat_floor(-4, 46, -4, 4, block="soul_sand")
        blocks[(42, 64, 0)] = "dried_ghast"
        w_nether = OverworldTestWorld(blocks=blocks, items={}, dimension="the_nether")
        ex, st = w_nether.session()
        memo_for(st).record_biome("soul_sand_valley", pos=[40, 64, 0], dimension="the_nether")
        skill = BiomeQuickAction(action="dried_ghast", radius=24)
        self.assertEqual(BiomeQuickAction.blocked(st), "")
        self.assertTrue(skill.can_start(st))
        drive(skill, ex, st)
        self.assertEqual(st.count("dried_ghast"), 1)
        self.assertTrue(any(c[0] == "dig" and c[1]["pos"] == [42, 64, 0] for c in w_nether.calls))
        self.assertEqual(skill.verify_done(st, {"dried_ghast": 0}), "")

        # Already holding dried_ghast in Nether -> EnvBlocked until Overworld
        with self.assertRaises(EnvBlocked) as ctx:
            drive(BiomeQuickAction(action="dried_ghast", radius=24), ex, st)
        self.assertEqual(ctx.exception.missing_predicate, "dimension:overworld")

    def test_dried_ghast_overworld_crafts_recipe_and_places_directly_into_water(self):
        blocks = _flat_floor()
        blocks[(2, 64, 0)] = "crafting_table"
        blocks[(2, 63, 1)] = "water"
        w = OverworldTestWorld(blocks=blocks, items={"soul_sand": 1, "ghast_tear": 8}, dimension="overworld")
        ex, st = w.session()
        skill = BiomeQuickAction(action="dried_ghast")
        drive(skill, ex, st)
        self.assertTrue(any(c[0] == "craft" and c[1]["item"] == "dried_ghast" for c in w.calls))
        places = [c[1] for c in w.calls if c[0] == "place" and c[1]["item"] == "dried_ghast"]
        self.assertEqual(len(places), 1)
        self.assertEqual(places[0]["pos"], [2, 63, 1])
        self.assertEqual(skill.verify_done(st), "")

        # Overworld without item or recipe -> cannot start
        empty_ow = OverworldTestWorld(blocks=_flat_floor(), items={}, dimension="overworld")
        _, st_empty = empty_ow.session()
        self.assertFalse(BiomeQuickAction(action="dried_ghast").can_start(st_empty))

    def test_crossbow_pillager_crafts_crossbow_when_materials_present(self):
        blocks = _flat_floor(-4, 20, -4, 4)
        blocks[(2, 64, 1)] = "crafting_table"
        pillager = {"id": 71, "name": "pillager", "type": "hostile", "pos": [15.5, 64.0, 0.5]}
        w = OverworldTestWorld(
            blocks=blocks,
            items={"iron_ingot": 2, "string": 2, "stick": 4, "oak_planks": 1, "arrow": 4},
            entities=[pillager],
        )
        ex, st = w.session()
        skill = BiomeQuickAction(action="crossbow_pillager")
        drive(skill, ex, st)
        crafted = [c[1]["item"] for c in w.calls if c[0] == "craft"]
        self.assertEqual(crafted, ["tripwire_hook", "crossbow"])
        self.assertEqual(len([c for c in w.calls if c[0] == "shoot"]), 1)
        self.assertEqual(skill.verify_done(st), "")

    def test_sightline_repositions_around_wall_blocking_copper_block(self):
        blocks = _flat_floor()
        # Solid wall across x=1 blocks LOS from (0.5, 64, 0.5) to (2, 64, 0)
        for z in (-1, 0, 1):
            for y in (64, 65, 66):
                blocks[(1, y, z)] = "stone"
        blocks[(2, 64, 0)] = "copper_block"
        w = OverworldTestWorld(blocks=blocks, items={"honeycomb": 1})
        ex, st = w.session()
        skill = HarvestHoneyAndWax(mode="wax_on")
        drive(skill, ex, st)
        self.assertTrue(any(c[0] == "move_to" for c in w.calls))
        self.assertEqual(w.blocks[(2, 64, 0)], "waxed_copper_block")
        self.assertEqual(skill.verify_done(st), "")

    def test_nine_biome_goals_prereqs_fallbacks_and_planner_expansion(self):
        nine_ids = (
            "axolotl_in_a_bucket",
            "safely_harvest_honey",
            "wax_on",
            "wax_off",
            "avoid_vibration",
            "brush_armadillo",
            "walk_on_powder_snow_with_leather_boots",
            "place_dried_ghast_in_water",
            "whos_the_pillager_now",
        )
        for gid in nine_ids:
            self.assertEqual(GOAL_MAP[gid].stage, "graduated", gid)
            self.assertTrue(GOAL_MAP[gid].requires_landmarks, gid)

        # The axolotl bucket fallback waits for the first iron-tier pick even with surplus ingots.
        st_axo = State()
        st_axo.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "dimension": "overworld", "pos": [0.5, 64.0, 0.5]})
        st_axo.set_inventory({"items": [{"name": "iron_ingot", "count": 3, "slot": 0}]})
        memo_for(st_axo).record_biome("lush_caves", pos=[30, 64, 0], dimension="overworld")
        memo_for(st_axo).record_landmark("axolotl", [30, 64, 0], dimension="overworld")
        rp_axo = RulePlanner(REGISTRY, ledger=(replace(GOAL_MAP["axolotl_in_a_bucket"], stage="graduated"),), include_stages=("graduated",), min_verified="offline")
        rp_axo.completed_advancements.add("minecraft:story/smelt_iron")
        self.assertIsNone(rp_axo.expand_objective_skill(st_axo)[0])
        rp_axo.completed_advancements.add("minecraft:story/iron_tools")
        self.assertIsNone(rp_axo.expand_objective_skill(st_axo)[0])
        st_axo.set_inventory({"items": [{"name": "iron_ingot", "count": 6, "slot": 0}]})
        self.assertIsNone(rp_axo.expand_objective_skill(st_axo)[0])
        st_axo.set_inventory({"items": [
            {"name": "iron_ingot", "count": 3, "slot": 0},
            {"name": "iron_pickaxe", "count": 1, "slot": 1, "durability": [210, 250]},
        ]})
        sk_axo, _ = rp_axo.expand_objective_skill(st_axo)
        self.assertIsNotNone(sk_axo)
        self.assertEqual(sk_axo.name, "craft_iron_gear")
        self.assertEqual(sk_axo.args["item"], "bucket")

        # Wax-on explores the nest before crafting shears, even with surplus iron.
        st_wax = State()
        st_wax.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "dimension": "overworld", "pos": [0.5, 64.0, 0.5]})
        st_wax.set_inventory({"items": [{"name": "iron_ingot", "count": 5, "slot": 0}, {"name": "oak_log", "count": 3, "slot": 1}]})
        memo_for(st_wax).record_landmark("bee_nest", [30, 66, 0], dimension="overworld")
        rp_wax = RulePlanner(REGISTRY, ledger=(replace(GOAL_MAP["wax_on"], stage="graduated"),), include_stages=("graduated",), min_verified="offline")
        sk_wax, _ = rp_wax.expand_objective_skill(st_wax)
        self.assertIsNotNone(sk_wax)
        self.assertEqual(sk_wax.name, "harvest_honey_wax")
        self.assertEqual(sk_wax.args["mode"], "wax_on")

        # brush_armadillo & powder_snow: filtered out when lacking items, actionable once materials present
        st_empty = State()
        st_empty.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "dimension": "overworld", "pos": [0.5, 64.0, 0.5]})
        st_empty.set_inventory({"items": []})
        memo_for(st_empty).record_landmark("savanna", [20, 64, 0], meta={"entity": "armadillo"})
        memo_for(st_empty).record_landmark("powder_snow", [20, 64, 0], dimension="overworld")
        g_pair = (
            replace(GOAL_MAP["brush_armadillo"], stage="graduated"),
            replace(GOAL_MAP["walk_on_powder_snow_with_leather_boots"], stage="graduated"),
        )
        self.assertEqual(rank_actionable_goals(st_empty, g_pair), [])

        st_empty.set_inventory({"items": [
            {"name": "copper_ingot", "count": 1, "slot": 0},
            {"name": "feather", "count": 1, "slot": 1},
            {"name": "stick", "count": 1, "slot": 2},
            {"name": "leather", "count": 4, "slot": 3},
        ]})
        self.assertEqual(len(rank_actionable_goals(st_empty, g_pair)), 2)

    def test_smelt_copper_converts_logs_to_planks_before_loading_fuel(self):
        from unittest.mock import patch
        from mcagent.skills.t2_overworld import _smelt_copper_ingots

        blocks = {(x, 63, z): "grass_block" for x in range(-4, 5) for z in range(-4, 5)}
        blocks[(2, 64, 0)] = "furnace"
        w = OverworldTestWorld(blocks=blocks, items={"raw_copper": 3, "oak_log": 1})
        ex, st = w.session()
        with patch("mcagent.skills.t2_overworld.time.sleep", return_value=None):
            gen = _smelt_copper_ingots(ex, st, 3, 16)
            for _ in gen:
                pass
        crafted = [args["item"] for op, args in w.calls if op == "craft"]
        self.assertIn("oak_planks", crafted)
        fuel_puts = [
            op["item"]
            for op_name, args in w.calls
            if op_name == "window_act"
            for op in args["ops"]
            if op.get("op") == "put" and op.get("to") == "fuel"
        ]
        self.assertEqual(fuel_puts, ["oak_planks"])
        self.assertEqual(w.items.get("copper_ingot", 0), 3)
        self.assertEqual(w.items.get("oak_log", 0), 0)
        self.assertEqual(w.items.get("oak_planks", 0), 2)


if __name__ == "__main__":
    unittest.main()
