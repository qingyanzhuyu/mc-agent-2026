"""Stage-2 workstations & entity interaction tests (L2 primitives + L3 skills)."""
from __future__ import annotations

import unittest
from copy import deepcopy
from unittest.mock import patch

import mcagent.skills  # noqa: F401
from mcagent.client import ApiError
from mcagent.loop.goals import GOALS, GOAL_MAP, goal_opportunity_available, rank_actionable_goals
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nether_gold, t2_workstations, village_supplies
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.recipes import craft_recipe
from mcagent.skills.registry import REGISTRY, contract_errors
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.t2_workstations import BrewPotion, CureZombieVillager, SmithNetheriteHoe, TradeVillager, TrimArmor
from mcagent.skills.testing import drive
from mcagent.skills.trade_smith_brew import brew_batch, smith_once, trade_once
from mcagent.skills.world_memo import memo_for

from test_nether_gold_barter import GoldWorld


def _drift_after_selection(world, select, x):
    """Model displacing the bot before move_local's fresh status read."""
    def observe(*args, **kwargs):
        result = select(*args, **kwargs)
        if result:
            world.st["pos"][0] = x
        return result

    return observe


class WorkstationWorld(ScriptedWorld):
    """Stateful ScriptedWorld for merchant, smithing, brewing, crafting, and entity ops."""

    def __init__(self, *, blocks=None, items=None, entities=None, merchant_options=None, item_meta=None, armor=None):
        ground = {(x, 63, z): "stone" for x in range(-4, 5) for z in range(-4, 5)}
        if blocks:
            ground.update({tuple(k): v for k, v in blocks.items()})
        super().__init__(blocks=ground, items=items or {})
        self.st["dimension"] = "overworld"
        self.entities, self.item_meta = list(entities or []), dict(item_meta or {})
        self.armor = dict(armor or {})
        self.merchant_options = list(merchant_options or [])
        self.smith = {"template": [], "base": [], "addition": [], "output": []}
        self.chest = []
        self.brew = {"bottles": [], "ingredient": [], "fuel": []}
        self.brew_fuel = self.brew_polls = self.brew_time = 0
        self.smith_empty_output = self.brew_hang = False

    _WORKSTATION_RECIPES = {
        "crafting_table": ({"oak_planks": 4}, 1, False),
        "smithing_table": ({"iron_ingot": 2, "oak_planks": 4}, 1, True),
        "brewing_stand": ({"blaze_rod": 1, "cobblestone": 3}, 1, True),
        "blaze_powder": ({"blaze_rod": 1}, 2, False),
        "glass_bottle": ({"glass": 3}, 3, True),
        "sugar": ({"sugar_cane": 1}, 1, False),
        "fermented_spider_eye": ({"spider_eye": 1, "brown_mushroom": 1, "sugar": 1}, 1, False),
        "ender_eye": ({"blaze_powder": 1, "ender_pearl": 1}, 1, False),
    }
    _ARMOR_RECIPES = {
        "iron_boots": ({"iron_ingot": 4}, 1, True),
        "iron_helmet": ({"iron_ingot": 5}, 1, True),
        "golden_boots": ({"gold_ingot": 4}, 1, True),
        "leather_boots": ({"leather": 4}, 1, True),
    }

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        if self.armor:
            inv["armor"] = deepcopy(self.armor)
        for row in inv["items"]:
            row.update(self.item_meta.get(row["name"], {}))
        return inv

    def _take_item(self, item: str, count: int = 1) -> None:
        self._need(item)
        if self.items[item] < count:
            raise ApiError("missing_item", f"need {count} {item}")
        self.items[item] -= count

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        if "find_blocks" in self._replies:
            return self._reply("find_blocks", dict(types=types, radius=radius, limit=limit, properties=properties, mature=mature))
        allowed, (cx, cy, cz), hits = set(types or ()), self.st["pos"], []
        for (bx, by, bz), name in sorted(self.blocks.items()):
            if not allowed or name in allowed:
                d = ((bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2) ** 0.5
                if d <= radius:
                    hits.append({"name": name, "pos": [bx, by, bz], "dist": round(d, 2)})
        hits.sort(key=lambda b: b["dist"])
        return {"total": len(hits), "blocks": hits[:limit]}

    def get_block(self, pos):
        block = super().get_block(pos)
        if block.get("name") == "water":
            block["properties"] = {"level": 0}
        return block

    def get_entities(self, radius=32, types=None):
        if "get_entities" in self._replies:
            return self._reply("get_entities", dict(radius=radius, types=types))
        allowed, (cx, cy, cz) = set(types or ()), self.st["pos"]
        return {"entities": [
            deepcopy(e) for e in self.entities
            if (not allowed or e.get("name") in allowed or e.get("type") in allowed)
            and ((e["pos"][0] - cx) ** 2 + (e["pos"][1] - cy) ** 2 + (e["pos"][2] - cz) ** 2) ** 0.5 <= radius
        ]}

    def craft(self, item, count=1, *, stop_on=None):
        if "craft" in self._replies:
            return self._reply("craft", dict(item=item, count=count, stop_on=stop_on))
        self.calls.append(("craft", {"item": item, "count": count}))
        if item == "diamond_hoe":
            self._take_item("diamond", 2 * count)
            self._take_item("stick", 2 * count)
            self.items["diamond_hoe"] = self.items.get("diamond_hoe", 0) + count
            return {"crafted": item, "gained": count}
        if item == "golden_apple":
            self._take_item("gold_ingot", 8 * count)
            self._take_item("apple", count)
            self.items["golden_apple"] = self.items.get("golden_apple", 0) + count
            return {"crafted": item, "gained": count}
        if recipe := self._WORKSTATION_RECIPES.get(item) or self._ARMOR_RECIPES.get(item):
            inputs, output, needs_table = recipe
            if item == "brewing_stand" and self.items.get("blackstone", 0) >= 3:
                inputs = {"blaze_rod": 1, "blackstone": 3}
            if needs_table and "crafting_table" not in self.blocks.values():
                raise ApiError("need_crafting_table")
            if any(self.items.get(name, 0) < qty * count for name, qty in inputs.items()):
                raise ApiError("missing_ingredients")
            for name, qty in inputs.items():
                self._take_item(name, qty * count)
            self.items[item] = self.items.get(item, 0) + output * count
            return {"crafted": item, "gained": output * count}
        raise ApiError("unknown_recipe", f"unsupported craft {item}")

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
        req = dict(item=item, target=target, ms=ms, timeout_ms=timeout_ms, source=source, stop_on=stop_on)
        if "use_item" in self._replies:
            return self._reply("use_item", req)
        self.calls.append(("use_item", {"item": item, "target": deepcopy(target)}))
        self._take_item(item, 1)
        return {"used": {item: 1}, "thrown": True}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        req = dict(pos=pos, entity_id=entity_id, item=item, stop_on=stop_on)
        if "interact" in self._replies:
            return self._reply("interact", req)
        self.calls.append(("interact", {"pos": pos, "entity_id": entity_id, "item": item}))
        cell = tuple(pos) if pos is not None else None
        if item == "glass_bottle" and self.blocks.get(cell) == "water":
            self._take_item(item)
            self.items["potion"] = self.items.get("potion", 0) + 1
            self.item_meta["potion"] = {"potion": "water"}
            return {"gained": {"potion": 1}, "target": pos}
        if item == "water_bucket" and cell is not None and cell not in self.blocks:
            self._take_item(item)
            self.items["bucket"] = self.items.get("bucket", 0) + 1
            self.blocks[cell] = "water"
            return {"changed": True, "target": pos}
        if item == "bucket" and self.blocks.get(cell) == "water":
            self._take_item(item)
            self.items["water_bucket"] = self.items.get("water_bucket", 0) + 1
            del self.blocks[cell]
            return {"changed": True, "target": pos}
        if item is not None:
            self._take_item(item, 1)
        return {"entity": {"id": entity_id}, "used": {item: 1} if item else {}}

    def window_view(self, target, *, stop_on=None):
        if "window_view" in self._replies:
            return self._reply("window_view", dict(target=target, stop_on=stop_on))
        if "entity_id" in target:
            return {"window": "merchant", "sections": {"payment1": [], "payment2": [], "output": []}, "options": deepcopy(self.merchant_options)}
        block = self.blocks.get(tuple(target["pos"]), "air")
        if block == "smithing_table":
            return {"window": "smithing", "target": "smithing_table", "sections": deepcopy(self.smith)}
        if block == "chest":
            return {"window": "generic_9x3", "target": "chest", "sections": {"container": deepcopy(self.chest)}}
        if block == "brewing_stand":
            if self.brew_polls > 0:
                self.brew_polls -= 1
                if self.brew_polls == 0 and not self.brew_hang:
                    self.brew_time = 0
                    ing = self.brew["ingredient"][0]["name"] if self.brew["ingredient"] else ""
                    self.brew["ingredient"] = []
                    for b in self.brew["bottles"]:
                        b.update(name="splash_potion", potion="weakness") if ing == "gunpowder" else b.update(potion="weakness" if ing == "fermented_spider_eye" else "mundane")
            return {"window": "brewing_stand", "target": "brewing_stand", "sections": deepcopy(self.brew), "info": {"fuel_left": self.brew_fuel, "brew_time_left": self.brew_time}}
        raise ApiError("no_window", f"no window for {block}")

    def window_act(self, target, ops, *, stop_on=None):
        if "window_act" in self._replies:
            return self._reply("window_act", dict(target=target, ops=ops, stop_on=stop_on))
        self.calls.append(("window_act", {"target": deepcopy(target), "ops": deepcopy(ops)}))
        done = []
        if "entity_id" in target:
            for op in ops:
                opt = next(o for o in self.merchant_options if o["index"] == op["option"])
                for pay in opt["give"]:
                    self._take_item(pay["name"], pay["count"])
                self.items[opt["get"]["name"]] = self.items.get(opt["get"]["name"], 0) + opt["get"]["count"]
                done.append({"op": "select", "option": op["option"]})
            return {"done": done, "window": self.window_view(target)}
        block = self.blocks.get(tuple(target["pos"]), "air")
        for op in ops:
            if op["op"] == "put":
                item, count, to = op["item"], op.get("count", 1), op["to"]
                self._take_item(item, count)
                if block == "smithing_table":
                    self.smith[to] = [{"name": item, "count": count}]
                    if all(self.smith[k] for k in ("template", "base", "addition")) and not self.smith_empty_output:
                        base, add, tpl = self.smith["base"][0]["name"], self.smith["addition"][0]["name"], self.smith["template"][0]["name"]
                        self.smith["output"] = [{"name": "netherite_hoe" if (base == "diamond_hoe" and add == "netherite_ingot" and "upgrade" in tpl) else base, "count": 1}]
                elif block == "brewing_stand":
                    if to == "fuel":
                        self.brew_fuel += 20 * count
                    elif to == "bottles":
                        self.brew["bottles"].append({"name": item, "count": count, "slot": len(self.brew["bottles"]), **self.item_meta.get(item, {})})
                    elif to == "ingredient":
                        self.brew["ingredient"], self.brew_polls, self.brew_time = [{"name": item, "count": count}], 2, 20
                done.append({"op": "put", "put": item, "count": count, "to": to})
            elif op["op"] == "take" and block == "smithing_table":
                row = self.smith["output"].pop(0)
                for k in ("template", "base", "addition"):
                    self.smith[k] = []
                self.items[row["name"]] = self.items.get(row["name"], 0) + row["count"]
                done.append({"op": "take", "took": {row["name"]: row["count"]}, "from": "output"})
            elif op["op"] == "take" and block in ("brewing_stand", "chest"):
                rows = self.brew["bottles"] if block == "brewing_stand" else self.chest
                b = rows.pop(next(i for i, row in enumerate(rows) if row["name"] == op["item"]))
                self.items[b["name"]] = self.items.get(b["name"], 0) + b["count"]
                if "potion" in b:
                    self.item_meta[b["name"]] = {"potion": b["potion"]}
                done.append({"op": "take", "took": {b["name"]: b["count"]}, "from": op["from"]})
        return {"done": done, "window": self.window_view(target)}


def _merchant_opts():
    return [
        {"index": 0, "available": False, "uses": 12, "max_uses": 12, "give": [{"name": "emerald", "count": 1}], "get": {"name": "bread", "count": 6}},
        {"index": 1, "available": True, "uses": 0, "max_uses": 12, "give": [{"name": "emerald", "count": 20}], "get": {"name": "golden_carrot", "count": 3}},
        {"index": 2, "available": True, "uses": 0, "max_uses": 12, "give": [{"name": "emerald", "count": 1}], "get": {"name": "bread", "count": 6}},
        {"index": 3, "available": True, "uses": 0, "max_uses": 12, "give": [{"name": "emerald", "count": 2}], "get": {"name": "golden_carrot", "count": 3}},
    ]


class Stage2WorkstationsTests(unittest.TestCase):
    def setUp(self):
        _COOLDOWN.clear()
        self.addCleanup(_COOLDOWN.clear)

    def test_registry_and_contract_checks(self):
        for cls in (TradeVillager, TrimArmor, SmithNetheriteHoe, BrewPotion, CureZombieVillager):
            with self.subTest(skill=cls.name):
                self.assertEqual(contract_errors(cls), [])
                self.assertEqual(cls.verified, "live")
                self.assertIs(REGISTRY.get(cls.name), cls)
        for fn in (trade_once, smith_once, brew_batch):
            self.assertNotIn(fn.__name__, REGISTRY)
            self.assertNotIn(fn, REGISTRY.values())

    def test_trade_once_prefers_affordable_option_and_confirms_delta(self):
        world = WorkstationWorld(items={"emerald": 5}, merchant_options=_merchant_opts())
        ex, state = world.session()
        drive(trade_once(ex, state, 101, preferred_items=("golden_carrot",)), ex)
        acts = [c["ops"] for m, c in world.calls if m == "window_act"]
        self.assertEqual(len(acts), 1)
        select_ops = [op for op in acts[0] if op.get("op") == "select"]
        self.assertEqual((len(select_ops), select_ops[0]["option"]), (1, 3))
        self.assertEqual((state.count("emerald"), state.count("golden_carrot")), (3, 3))

    def test_trade_once_no_affordable_option_replans_without_window_act(self):
        world = WorkstationWorld(items={"emerald": 1}, merchant_options=_merchant_opts()[:2])
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(trade_once(ex, state, 101), ex)
        self.assertEqual(ex.acts, ["window/view"])

    def test_trade_once_window_failure_or_unconfirmed_delta_replans(self):
        for reply in (ApiError("option_unavailable", "locked"), {"done": [{"op": "select", "option": 2}]}):
            with self.subTest(reply=reply):
                world = WorkstationWorld(items={"emerald": 5}, merchant_options=_merchant_opts())
                world.queue("window_act", reply)
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(trade_once(ex, state, 101), ex)
                world.assert_exhausted()

    def test_smith_once_armor_trim_and_netherite_upgrade(self):
        w1 = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "emerald": 1})
        ex1, st1 = w1.session()
        drive(smith_once(ex1, st1, (2, 64, 0), template="coast_armor_trim_smithing_template", base="iron_chestplate", addition="emerald", expected_output="iron_chestplate"), ex1)
        self.assertEqual((st1.count("iron_chestplate"), st1.count("coast_armor_trim_smithing_template"), st1.count("emerald")), (1, 0, 0))

        w2 = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"netherite_upgrade_smithing_template": 1, "diamond_hoe": 1, "netherite_ingot": 1})
        ex2, st2 = w2.session()
        drive(smith_once(ex2, st2, (2, 64, 0), template="netherite_upgrade_smithing_template", base="diamond_hoe", addition="netherite_ingot", expected_output="netherite_hoe"), ex2)
        self.assertEqual((st2.count("netherite_hoe"), st2.count("diamond_hoe"), st2.count("netherite_ingot")), (1, 0, 0))

    def test_smith_once_empty_output_or_wrong_window_replans(self):
        w_empty = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"netherite_upgrade_smithing_template": 1, "diamond_hoe": 1, "netherite_ingot": 1})
        w_empty.smith_empty_output = True
        ex1, st1 = w_empty.session()
        with self.assertRaises(Replan):
            drive(smith_once(ex1, st1, (2, 64, 0), template="netherite_upgrade_smithing_template", base="diamond_hoe", addition="netherite_ingot"), ex1)

        w_bad = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"netherite_upgrade_smithing_template": 1, "diamond_hoe": 1, "netherite_ingot": 1})
        w_bad.queue("window_view", {"window": "generic_9x3", "sections": {"container": []}})
        ex2, st2 = w_bad.session()
        with self.assertRaises(Replan):
            drive(smith_once(ex2, st2, (2, 64, 0), template="netherite_upgrade_smithing_template", base="diamond_hoe", addition="netherite_ingot"), ex2)
        self.assertEqual(ex2.acts, ["window/view"])

    def test_brew_batch_happy_path_and_timeout(self):
        world = WorkstationWorld(blocks={(2, 64, 0): "brewing_stand"}, items={"blaze_powder": 1, "potion": 1, "redstone": 1}, item_meta={"potion": {"potion": "water"}})
        ex, state = world.session()
        drive(brew_batch(ex, state, (2, 64, 0), bottle_item="potion", ingredient="redstone", poll_sleep_s=0.0, sleep_fn=lambda _: None), ex)
        self.assertEqual((state.count("blaze_powder"), state.count("redstone"), state.count("potion")), (0, 0, 1))

        w_to = WorkstationWorld(blocks={(2, 64, 0): "brewing_stand"}, items={"blaze_powder": 1, "potion": 1, "redstone": 1})
        w_to.brew_hang = True
        ex_t, st_t = w_to.session()
        with self.assertRaises(Replan):
            drive(brew_batch(ex_t, st_t, (2, 64, 0), bottle_item="potion", ingredient="redstone", max_polls=2, poll_sleep_s=0.0, sleep_fn=lambda _: None), ex_t)

    def test_trade_villager_happy_path_and_env_blocked(self):
        world = WorkstationWorld(items={"emerald": 5}, entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [2.5, 64.0, 0.5]}], merchant_options=_merchant_opts())
        ex, state = world.session()
        before, skill = dict(world.items), TradeVillager()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state, before), "")

        ex_n, st_n = WorkstationWorld(items={"emerald": 5}, entities=[]).session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(TradeVillager(), ex_n, st_n)
        self.assertEqual((caught.exception.missing_predicate, caught.exception.wake_on), ("villager", "chunk_moved"))

    def test_trade_villager_keeps_selected_stance_after_two_blocks_of_extra_distance(self):
        villager = {"id": 101, "name": "villager", "type": "villager", "pos": [8.5, 64, 0.5]}
        world = WorkstationWorld(
            blocks={(7, 63, 0): "stone"}, items={"emerald": 5}, entities=[villager],
            merchant_options=[_merchant_opts()[2]],
        )
        ex, state = world.session()
        drift = _drift_after_selection(world, t2_workstations._stand_for, -2.5)

        with patch.object(t2_workstations, "_stand_for", side_effect=drift):
            drive(TradeVillager(radius=8), ex, state)

        self.assertEqual(tuple(state.pos), (7.5, 64, 0.5))
        self.assertEqual(state.count("bread"), 6)

    def test_trade_villager_uses_village_and_badlands_floors(self):
        def land_on_path(world, *, pos, **request):
            world.st["pos"] = [pos[0], 63.9, pos[2]]
            return {"pos": world.st["pos"]}

        for floors in (("dirt_path", "farmland"), ("mud_bricks",), ("red_terracotta",)):
            with self.subTest(floors=floors):
                lowered = floors[0] == "dirt_path"
                feet_y = 63.9 if lowered else 64
                world = WorkstationWorld(
                    blocks={(x, 63, z): floors[x % len(floors)] for x in range(-4, 8) for z in range(-4, 5)},
                    items={"emerald": 1}, merchant_options=[_merchant_opts()[2]],
                    entities=[{"id": 101, "name": "villager", "pos": [5.5, feet_y, 0.5]}],
                )
                world.st["pos"][1] = feet_y
                if lowered:
                    world.queue("move_to", land_on_path)
                ex, state = world.session()
                records = drive(TradeVillager(radius=8), ex, state)

                self.assertEqual([r["pos"] for r in records if r["op"] == "move_to"], [[4.5, 64, 0.5]])
                self.assertEqual(state.pos[1], feet_y)
                self.assertEqual(state.count("bread"), 6)

    def test_trade_villager_can_interact_from_current_lowered_surface(self):
        world = WorkstationWorld(
            blocks={(0, 63, 0): "farmland"}, items={"emerald": 1}, merchant_options=[_merchant_opts()[2]],
            entities=[{"id": 101, "name": "villager", "pos": [2.5, 64, 0.5]}],
        )
        world.st["pos"] = [0.5, 63.9, 0.5]
        ex, state = world.session()

        drive(TradeVillager(radius=8), ex, state)

        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("bread"), 6)

    @patch("mcagent.skills.t2_workstations.time")
    def test_trade_villager_chases_before_cooling_down(self, clock):
        def arrive_and_drift(world, *, pos, **request):
            world.st["pos"] = list(pos)
            world.entities[0]["pos"] = [pos[0] + 4, pos[1], pos[2]]
            return {"pos": pos}

        def arrive(world, *, pos, **request):
            world.st["pos"] = list(pos)
            return {"pos": pos}

        # C-1567：村民每次挪开都重读位置，最多追 4 次；移动 3 次后仍能追到。
        for drifts in (0, 3, 5):
            with self.subTest(drifts=drifts):
                world = WorkstationWorld(
                    blocks={(x, 63, 0): "stone" for x in range(5, 60)},
                    items={"emerald": 1}, merchant_options=[_merchant_opts()[2]],
                    entities=[{"id": 101, "name": "villager", "pos": [5.5, 64, 0.5]}],
                )
                world.queue("move_to", *([arrive_and_drift] * drifts), *(() if drifts == 5 else (arrive,)))
                ex, state = world.session()
                clock.monotonic.return_value = 100
                if drifts == 5:
                    with self.assertRaises(EnvBlocked):
                        drive(TradeVillager(radius=8), ex, state)
                    self.assertNotIn("window/view", ex.acts)
                else:
                    drive(TradeVillager(radius=8), ex, state)
                    self.assertEqual(state.count("bread"), 6)
                moves = [req["pos"] for act, req in world.calls if act == "move_to"]
                self.assertEqual(moves, [[4.5 + 3 * i, 64, 0.5] for i in range(len(moves))])
                self.assertEqual(len(moves), drifts + 1 if drifts < 5 else 5)
                world.assert_exhausted()
                if drifts == 5:
                    # Once the same merchant is in range, only the timer should block it.
                    world.entities[0]["pos"] = [state.pos[0] + 1, *state.pos[1:]]
                    clock.monotonic.return_value = 144
                    ex.acts.clear()
                    with self.assertRaises(EnvBlocked):
                        drive(TradeVillager(radius=8), ex, state)
                    self.assertEqual(ex.acts, [])
                    clock.monotonic.return_value = 145
                    drive(TradeVillager(radius=8), ex, state)
                    self.assertEqual(state.count("bread"), 6)
                    self.assertNotIn("move_to", ex.acts)

    def test_village_hay_is_collected_after_stance_moves_outside_scan_radius(self):
        hay = (11, 64, 0)
        world = WorkstationWorld(blocks={hay: "hay_block", (10, 63, 0): "stone"})
        ex, state = world.session()
        visit = village_supplies.VillageSupplies(ex, state, (8.5, 64, 0.5))
        drift = _drift_after_selection(world, village_supplies._stand_for, -3.5)

        with patch.object(village_supplies, "_stand_for", side_effect=drift):
            drive(visit._gather_hay(), ex)

        self.assertEqual(tuple(state.pos), (10.5, 64, 0.5))
        self.assertEqual(state.count("hay_block"), 1)

    def test_nether_gold_is_mined_when_fresh_stance_distance_exceeds_scan_radius(self):
        ore = (23, 64, 0)
        blocks = {(x, 63, 0): "netherrack" for x in range(5, 24)}
        blocks[ore] = nether_gold.GOLD_ORE
        world = GoldWorld(blocks=blocks, items={"wooden_pickaxe": 1})
        ex, state = world.session()
        drift = _drift_after_selection(world, nether_gold.level_lane_clear, -3.5)

        with patch.object(nether_gold, "level_lane_clear", side_effect=drift):
            drive(nether_gold._mine_nuggets(ex, state, 1, nether_gold.nether_work_guard(ex, state)), ex)

        self.assertEqual(tuple(state.pos), (22.5, 64, 0.5))
        self.assertGreaterEqual(state.count("gold_nugget"), 1)

    def test_trade_villager_switches_after_movement_miss_but_not_interruption(self):
        first = {"id": 101, "name": "villager", "type": "villager", "pos": [6.5, 64.0, 0.5]}
        second = {"id": 102, "name": "villager", "type": "villager", "pos": [10.5, 64.0, 0.5]}

        def arrive(world, **request):
            world.st["pos"] = [9.5, 64.0, 0.5]
            return {"pos": world.st["pos"]}

        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                world = WorkstationWorld(
                    blocks={(5, 63, 0): "stone", (9, 63, 0): "stone"}, items={"emerald": 5},
                    entities=[first, second], merchant_options=_merchant_opts(),
                )
                if interrupted:
                    world.queue("move_to", {"interrupted_by": "hurt"})
                else:
                    world.queue("move_to", ApiError("stalled", "stalled_early"), arrive)
                ex, state = world.session()
                if interrupted:
                    with self.assertRaises(Replan) as caught:
                        drive(TradeVillager(), ex, state)
                    self.assertNotIsInstance(caught.exception, EnvBlocked)
                    self.assertEqual(ex.acts, ["move_to"])
                else:
                    records = drive(TradeVillager(), ex, state)
                    self.assertEqual([r["pos"] for r in records if r["op"] == "move_to"],
                                     [[5.5, 64, 0.5], [9.5, 64, 0.5]])
                    self.assertEqual([r["entity_id"] for r in records if r["op"] == "trade_evidence"], [102])
                world.assert_exhausted()

    def test_trim_armor_switches_station_after_stall_or_cached_rejection(self):
        first, second = (6, 64, 0), (10, 64, 0)

        def arrive(world, **request):
            world.st["pos"] = [9.5, 64.0, 1.5]
            return {"pos": world.st["pos"]}

        for source in ("scan", "memo"):
            for cached in (False, True):
                with self.subTest(source=source, cached=cached):
                    world = WorkstationWorld(
                        blocks={first: "smithing_table", second: "smithing_table", (9, 63, 1): "stone"},
                        items={"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "emerald": 1},
                    )
                    world.queue("move_to", ApiError("stalled", "stalled_early"), arrive)
                    world.queue("control", *([{"moved": 0, "on_ground": True}, {"released": True}] * 3))
                    ex, state = world.session()
                    memo = memo_for(state)
                    if source == "memo":
                        world.queue("find_blocks", {"blocks": []})
                        for pos in (first, second):
                            memo.record_station("smithing_table", pos)
                    if cached:
                        with self.assertRaisesRegex(Replan, "stalled_early"):
                            ex.move_to(pos=list(first), rng=2, retries=0)
                        world.calls.clear()
                    records = drive(TrimArmor(), ex, state)
                    self.assertEqual(
                        [tuple(c["pos"]) for m, c in world.calls if m == "move_to"],
                        [second] if cached else [first, second],
                    )
                    misses = [r["error_code"] for r in records if r["op"] == "move_to" and "error_code" in r]
                    self.assertEqual(misses, ["unreachable_recent" if cached else "stalled"])
                    self.assertTrue(memo.is_blocked(first, category="station"))
                    self.assertEqual(state.count("emerald"), 0)
                    world.assert_exhausted()

    def test_trim_armor_suspends_when_no_station_remains(self):
        pos = (6, 64, 0)
        world = WorkstationWorld(
            blocks={pos: "smithing_table"},
            items={"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "emerald": 1},
        )
        world.queue("move_to", ApiError("stalled", "stalled_early"))
        world.queue("control", *([{"moved": 0, "on_ground": True}, {"released": True}] * 3))
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(TrimArmor(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "station_ready:smithing_table")
        self.assertEqual(ex.acts, ["move_to"] + ["control"] * 6)
        world.assert_exhausted()

    def test_trim_armor_does_not_switch_after_movement_interruption(self):
        world = WorkstationWorld(
            blocks={(6, 64, 0): "smithing_table", (10, 64, 0): "smithing_table"},
            items={"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "emerald": 1},
        )
        world.queue("move_to", {"interrupted_by": "hurt"})
        ex, state = world.session()
        with self.assertRaises(Replan) as caught:
            drive(TrimArmor(), ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertFalse(memo_for(state).is_blocked((6, 64, 0), category="station"))

    def test_trim_armor_happy_path_missing_materials_and_missing_station(self):
        world = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "emerald": 1})
        ex, state = world.session()
        before, skill = dict(world.items), TrimArmor()
        drive(skill, ex, state)
        self.assertTrue(memo_for(state).has_station("smithing_table"))
        self.assertEqual(skill.verify_done(state, before), "")

        ex_m, st_m = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"iron_chestplate": 1}).session()
        with self.assertRaises(Replan):
            drive(TrimArmor(), ex_m, st_m)

        ex_s, st_s = WorkstationWorld(items={"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "emerald": 1}).session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(TrimArmor(), ex_s, st_s)
        self.assertEqual(caught.exception.missing_predicate, "station_ready:smithing_table")

    def test_trim_crafts_and_places_smithing_table_then_uses_remaining_material(self):
        table = (0, 64, 2)
        template = "coast_armor_trim_smithing_template"
        items = {template: 1, "iron_chestplate": 1, "iron_ingot": 2, "oak_planks": 4, "emerald": 1}
        world = WorkstationWorld(blocks={table: "crafting_table"}, items=items)
        ex, state = world.session()
        skill = TrimArmor()
        with patch.object(t2_workstations, "card_hit") as hit:
            records = drive(skill, ex, state)
        self.assertTrue(any(call.args[0] == "C-652" and "smithing_table" in call.args[1]
                            for call in hit.call_args_list))
        evidence = next(row for row in records if row["op"] == "trim_armor_evidence")
        self.assertEqual(evidence["material"], "emerald")
        self.assertEqual(skill.verify_done(state, items), "")
        self.assertEqual((state.count("iron_ingot"), state.count("oak_planks")), (0, 0))
        self.assertEqual(state.count("smithing_table"), 1)
        self.assertFalse(memo_for(state).has_station("smithing_table"))
        self.assertEqual(world.blocks[table], "crafting_table")

    def test_trim_crafts_boots_for_equipped_only_armor_and_preserves_last_iron_for_smith(self):
        template = "coast_armor_trim_smithing_template"
        items = {template: 1, "iron_ingot": 7, "oak_planks": 8}
        equipped = {"chest": {"name": "iron_chestplate", "count": 1, "slot": 6}}
        world = WorkstationWorld(items=items, armor=equipped)
        ex, state = world.session()
        skill = TrimArmor()
        self.assertEqual(state.count("iron_chestplate"), 1)
        self.assertEqual(skill.blocked(state), "")
        self.assertTrue(skill.opportunity_ready(state))
        records = drive(skill, ex, state)
        self.assertEqual(
            [c["item"] for m, c in world.calls if m == "craft"],
            ["crafting_table", "iron_boots", "smithing_table"],
        )
        self.assertTrue(memo_for(state).has_station("crafting_table"))
        ops = [op for m, c in world.calls if m == "window_act" for op in c["ops"]]
        self.assertEqual([(op["to"], op["item"], op["count"]) for op in ops if op["op"] == "put"], [
            ("template", template, 1), ("base", "iron_boots", 1), ("addition", "iron_ingot", 1),
        ])
        self.assertTrue(any(op["op"] == "take" and op["from"] == "output" for op in ops))
        evidence = next(row for row in records if row["op"] == "trim_armor_evidence")
        self.assertEqual((evidence["armor"], evidence["material"]), ("iron_boots", "iron_ingot"))
        self.assertEqual(skill.verify_done(state, items), "")
        self.assertEqual((state.count(template), state.count("iron_ingot"), state.count("iron_boots")), (0, 0, 1))
        self.assertEqual(world.armor, equipped)

    def test_trim_does_not_craft_base_if_combined_budget_is_infeasible(self):
        template = "coast_armor_trim_smithing_template"
        cases = (
            {"iron_ingot": 6, "oak_planks": 8},
            {"iron_ingot": 7, "oak_planks": 7},
            {"iron_ingot": 2, "gold_ingot": 4, "oak_planks": 8},
            {"iron_ingot": 2, "leather": 4, "oak_planks": 8},
        )
        for stock in cases:
            with self.subTest(stock=stock):
                items = {template: 1, **stock}
                world = WorkstationWorld(items=items)
                ex, state = world.session()
                self.assertTrue(TrimArmor.blocked(state))
                self.assertFalse(TrimArmor.opportunity_ready(state))
                with self.assertRaises(Replan):
                    drive(TrimArmor(), ex, state)
                self.assertEqual(world.items, items)
                self.assertFalse(any(m in ("craft", "place", "window_act") for m, _ in world.calls))

    def test_trim_crafts_base_with_existing_stations_and_uses_a_true_addition(self):
        template = "coast_armor_trim_smithing_template"
        crafting, smithing = (0, 64, 2), (2, 64, 0)
        for base, stock, material, equipped in (
            ("iron_boots", {"iron_ingot": 5}, "iron_ingot", {}),
            ("iron_boots", {"iron_ingot": 5}, "iron_ingot", {
                "feet": {"name": "iron_boots", "count": 1, "slot": 8},
            }),
            ("iron_helmet", {"iron_ingot": 6}, "iron_ingot", {
                "feet": {"name": "iron_boots", "count": 1, "slot": 8},
            }),
            ("golden_boots", {"gold_ingot": 4, "copper_ingot": 1}, "copper_ingot", {}),
            ("leather_boots", {"leather": 4, "amethyst_shard": 1}, "amethyst_shard", {}),
        ):
            with self.subTest(base=base):
                items = {template: 1, **stock}
                blocks = {crafting: "crafting_table", smithing: "smithing_table"}
                world = WorkstationWorld(blocks=blocks, items=items, armor=equipped)
                ex, state = world.session()
                for pos, station in blocks.items():
                    memo_for(state).record_station(station, pos, dimension="overworld")
                skill = TrimArmor()
                self.assertEqual(skill.blocked(state), "")
                records = drive(skill, ex, state)
                self.assertEqual([c["item"] for m, c in world.calls if m == "craft"], [base])
                evidence = next(row for row in records if row["op"] == "trim_armor_evidence")
                self.assertEqual((evidence["armor"], evidence["material"]), (base, material))
                self.assertEqual(skill.verify_done(state, items), "")

    def test_trim_revalidates_remembered_station_before_using_its_budget(self):
        items = {"coast_armor_trim_smithing_template": 1, "iron_ingot": 5}
        world = WorkstationWorld(items=items, blocks={(0, 64, 2): "crafting_table"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station("crafting_table", (0, 64, 2), dimension="overworld")
        memo.record_station("smithing_table", (2, 64, 0), dimension="overworld")
        self.assertEqual(TrimArmor.blocked(state), "")
        with self.assertRaises(Replan):
            drive(TrimArmor(), ex, state)
        self.assertFalse(memo.has_station("smithing_table"))
        self.assertEqual(world.items, items)
        self.assertFalse(any(m in ("craft", "place", "window_act") for m, _ in world.calls))

    def test_trim_does_not_spend_materials_if_stations_cannot_both_be_placed(self):
        items = {"coast_armor_trim_smithing_template": 1, "iron_ingot": 7, "oak_planks": 8}
        blocks = {(x, 63, z): "air" for x, z in ((-1, 0), (0, -1), (0, 1))}
        world = WorkstationWorld(items=items, blocks=blocks)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(TrimArmor(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "station_ready:smithing_table")
        self.assertEqual(world.items, items)
        self.assertFalse(any(m in ("craft", "place", "window_act") for m, _ in world.calls))

    def test_trim_opportunity_requires_a_complete_cached_budget_even_for_bag_armor(self):
        base = {"coast_armor_trim_smithing_template": 1, "iron_chestplate": 1}
        for supplies, ready in (
            ({"iron_ingot": 1}, False),
            ({"iron_ingot": 2, "oak_planks": 8}, False),
            ({"iron_ingot": 3, "oak_planks": 7}, False),
            ({"iron_ingot": 3, "oak_planks": 8}, True),
            ({"iron_ingot": 2, "oak_planks": 4, "crafting_table": 1, "emerald": 1}, True),
            ({"iron_ingot": 1, "smithing_table": 1}, True),
        ):
            with self.subTest(supplies=supplies):
                _, state = WorkstationWorld(items={**base, **supplies}).session()
                self.assertEqual(TrimArmor.blocked(state), "")
                self.assertEqual(TrimArmor.opportunity_ready(state), ready)

        _, state = WorkstationWorld(items={**base, "iron_ingot": 1}).session()
        memo = memo_for(state)
        memo.record_station("smithing_table", (32, 64, 0), dimension="overworld")
        self.assertFalse(TrimArmor.opportunity_ready(state))
        memo.record_station("smithing_table", (2, 64, 0), dimension="overworld")
        self.assertTrue(TrimArmor.opportunity_ready(state))

    def test_station_craft_does_not_spend_last_trim_material_or_brewing_fuel(self):
        cases = (
            (TrimArmor(), "smithing_table", {
                "coast_armor_trim_smithing_template": 1, "iron_chestplate": 1, "iron_ingot": 2, "oak_planks": 4,
            }),
            (BrewPotion(), "brewing_stand", {
                "blaze_rod": 1, "cobblestone": 3, "potion": 1, "redstone": 1,
            }),
        )
        for skill, station, items in cases:
            with self.subTest(station=station):
                world = WorkstationWorld(blocks={(0, 64, 2): "crafting_table"}, items=items)
                with self.assertRaises(EnvBlocked) as caught:
                    drive(skill, *world.session())
                self.assertEqual(caught.exception.missing_predicate, f"station_ready:{station}")
                self.assertEqual(world.items, items)

    def test_smith_netherite_hoe_happy_path_and_missing_materials(self):
        world = WorkstationWorld(blocks={(0, 64, 2): "crafting_table", (2, 64, 0): "smithing_table"}, items={"netherite_upgrade_smithing_template": 1, "netherite_ingot": 1, "diamond": 2, "stick": 2})
        ex, state = world.session()
        before, skill = dict(world.items), SmithNetheriteHoe()
        drive(skill, ex, state)
        self.assertEqual(state.count("netherite_hoe"), 1)
        self.assertIn("craft", ex.acts)
        self.assertEqual(skill.verify_done(state, before), "")

        ex_m, st_m = WorkstationWorld(blocks={(2, 64, 0): "smithing_table"}, items={"diamond_hoe": 1}).session()
        with self.assertRaises(Replan):
            drive(SmithNetheriteHoe(), ex_m, st_m)

    def test_brew_potion_mundane_weakness_and_missing_ingredients(self):
        w_mun = WorkstationWorld(items={"brewing_stand": 1, "blaze_powder": 1, "potion": 1, "redstone": 1}, item_meta={"potion": {"potion": "water"}})
        ex1, st1 = w_mun.session()
        b1, s1 = dict(w_mun.items), BrewPotion(recipe="mundane")
        s1._sleep_fn = lambda _: None
        drive(s1, ex1, st1)
        self.assertIn("place", ex1.acts)
        self.assertEqual(s1.verify_done(st1, b1), "")

        w_wk = WorkstationWorld(blocks={(2, 64, 0): "brewing_stand"}, items={"blaze_powder": 1, "potion": 1, "fermented_spider_eye": 1, "gunpowder": 1}, item_meta={"potion": {"potion": "water"}})
        ex2, st2 = w_wk.session()
        b2, s2 = dict(w_wk.items), BrewPotion(recipe="weakness")
        s2._sleep_fn = lambda _: None
        drive(s2, ex2, st2)
        self.assertEqual(st2.count("splash_potion"), 1)
        self.assertEqual(s2.verify_done(st2, b2), "")

        with self.assertRaises(Replan):
            drive(BrewPotion(recipe="mundane"), *WorkstationWorld(blocks={(2, 64, 0): "brewing_stand"}, items={}).session())

    def test_brew_fills_empty_bottle_before_loading_stand(self):
        water = (1, 63, 0)
        for bottle in ({"glass_bottle": 1}, {"glass": 3}):
            with self.subTest(bottle=bottle):
                items = {"redstone": 1, "blaze_rod": 1, **bottle}
                world = WorkstationWorld(
                    blocks={water: "water", (2, 64, 0): "brewing_stand", (0, 64, 2): "crafting_table"},
                    items=items,
                )
                ex, state = world.session()
                memo_for(state).record_landmark("water_source", water, dimension="overworld")
                skill = BrewPotion()
                skill._sleep_fn = lambda _: None
                self.assertEqual(BrewPotion.blocked(state), "")
                self.assertTrue(skill.can_start(state))
                drive(skill, ex, state)
                fill = next(i for i, (op, args) in enumerate(world.calls)
                            if op == "interact" and args["item"] == "glass_bottle")
                load = next(i for i, (op, args) in enumerate(world.calls)
                            if op == "window_act" and args["ops"][0].get("to") == "bottles")
                self.assertEqual(world.calls[fill][1]["pos"], list(water))
                self.assertLess(fill, load)
                self.assertEqual(world.item_meta["potion"]["potion"], "mundane")
                self.assertEqual(skill.verify_done(state, items), "")

    def test_brew_recovers_temporary_water_before_loading_stand(self):
        basin = (1, 63, 0)
        world = WorkstationWorld(
            blocks={(1, 62, 0): "stone", (-2, 64, 0): "brewing_stand"},
            items={"redstone": 1, "blaze_rod": 1, "glass_bottle": 1, "water_bucket": 1},
        )
        world.blocks.pop(basin)
        ex, state = world.session()
        skill = BrewPotion()
        skill._sleep_fn = lambda _: None
        self.assertEqual(BrewPotion.blocked(state), "")
        drive(skill, ex, state)
        self.assertEqual([(args["item"], args["pos"]) for op, args in world.calls if op == "interact"],
                         [(item, list(basin)) for item in ("water_bucket", "glass_bottle", "bucket")])
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(world.item_meta["potion"]["potion"], "mundane")

    def test_brew_refuses_to_load_stand_after_unconfirmed_fill(self):
        water = (1, 63, 0)
        world = WorkstationWorld(
            blocks={water: "water", (2, 64, 0): "brewing_stand"},
            items={"redstone": 1, "blaze_rod": 1, "glass_bottle": 1},
        )
        world.queue("interact", {"changed": True})
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(BrewPotion(), ex, state)
        self.assertEqual(state.count("redstone"), 1)
        self.assertNotIn("window_act", ex.acts)

    def test_brew_ledger_orders_sand_glass_and_redstone_without_overgathering(self):
        goal = GOAL_MAP["brew_potion"]
        _, state = WorkstationWorld(items={"blaze_rod": 1, "glass": 1}).session()
        pending = goal.for_state(state)
        self.assertIn("redstone>=1", pending.prereq_items)
        self.assertIn(("sand|red_sand>=2", "gather_sand", (("count", 2),)), pending.gather_fallbacks)
        self.assertIn(("glass>=3", "smelt_glass", (("count", 3),)), pending.gather_fallbacks)
        _, state = WorkstationWorld(items={"blaze_rod": 1, "glass_bottle": 1}).session()
        self.assertEqual([name for _, name, _ in goal.for_state(state).gather_fallbacks], ["gather_redstone"])

    def test_cure_ledger_direct_with_real_kit_and_no_geographic_or_brew_prerequisites(self):
        goal = GOAL_MAP["cure_zombie_villager"]
        for apple in ({"golden_apple": 1}, {"gold_ingot": 8, "apple": 1}):
            with self.subTest(apple=apple):
                _, state = WorkstationWorld(items={"splash_potion": 1, **apple},
                                            item_meta={"splash_potion": {"potion": "weakness"}}).session()
                self.assertTrue(goal_opportunity_available(goal, state))
                self.assertEqual(next(step.step_goal.id for step in rank_actionable_goals(
                    state, GOALS, target_goal=goal.id,
                ) if step.root_goal.id == goal.id), goal.id)
        _, state = WorkstationWorld(items={"splash_potion": 1, "golden_apple": 1},
                                    item_meta={"splash_potion": {"potion": "poison"}}).session()
        self.assertFalse(goal_opportunity_available(goal, state))

    def test_cure_takes_only_missing_supplies_from_nearby_chest_and_stand(self):
        world = WorkstationWorld(
            blocks={(0, 64, 2): "chest", (0, 64, -2): "brewing_stand"},
            entities=[{"id": 203, "name": "zombie_villager", "pos": [2.5, 64.0, 0.5]}],
        )
        world.chest = [{"name": "golden_apple", "count": 1}, {"name": "redstone", "count": 1},
                       {"name": "splash_potion", "count": 1, "potion": "poison"}]
        world.brew["bottles"] = [{"name": "splash_potion", "count": 1, "potion": "weakness"}]
        ex, state = world.session()
        state.st["nearest_hostile"] = {"name": "zombie_villager", "dist": 2}
        self.assertTrue(goal_opportunity_available(GOAL_MAP["cure_zombie_villager"], state))
        self.assertEqual(CureZombieVillager.blocked(state), "")
        skill = CureZombieVillager()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state, {}), "")
        self.assertEqual([row["name"] for row in world.chest], ["redstone", "splash_potion"])
        self.assertEqual(world.brew["bottles"], [])
        self.assertEqual(world.item_meta["splash_potion"]["potion"], "weakness")
        self.assertEqual([args["target"] for op, args in world.calls if op == "use_item"], [{"entity_id": 203}])

    def test_cure_brews_weakness_with_carried_ingredients_when_no_potion_loot(self):
        world = WorkstationWorld(
            blocks={(2, 64, 0): "brewing_stand", (1, 63, 0): "water"},
            items={"golden_apple": 1, "blaze_powder": 1, "glass_bottle": 1, "gunpowder": 1,
                   "spider_eye": 1, "brown_mushroom": 1, "sugar_cane": 1},
            entities=[{"id": 203, "name": "zombie_villager", "pos": [2.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("water_source", (1, 63, 0), dimension="overworld")
        skill = CureZombieVillager()
        with patch.object(BrewPotion, "_sleep_fn", new=staticmethod(lambda _: None)):
            drive(skill, ex, state)
        bottle_types = [op["potion"] for method, args in world.calls if method == "window_act"
                        for op in args["ops"] if op.get("to") == "bottles"]
        self.assertEqual(bottle_types, ["water", "weakness"])
        self.assertEqual(skill.verify_done(state, {"golden_apple": 1}), "")
        self.assertEqual(state.count("spider_eye"), 0)
        self.assertEqual(state.count("gunpowder"), 0)

    def test_brew_crafts_stand_at_portable_table_and_makes_fuel(self):
        for stone in ("cobblestone", "blackstone"):
            with self.subTest(stone=stone):
                items = {"crafting_table": 1, "blaze_rod": 2, stone: 3, "potion": 1, "redstone": 1}
                world = WorkstationWorld(items=items, item_meta={"potion": {"potion": "water"}})
                world.passive_dig_drops = frozenset({"crafting_table"})
                ex, state = world.session()
                skill = BrewPotion()
                skill._sleep_fn = lambda _: None
                drive(skill, ex, state)
                self.assertEqual(skill.verify_done(state, items), "")
                self.assertEqual(world.item_meta["potion"]["potion"], "mundane")
                self.assertEqual((state.count("blaze_rod"), state.count(stone), state.count("blaze_powder")), (0, 0, 1))
                self.assertEqual(state.count("crafting_table"), 1)
                (pos,) = memo_for(state).stations("brewing_stand", dimension="overworld")
                self.assertEqual(world.blocks[tuple(pos)], "brewing_stand")

    def test_workstation_chain_recipes_craft_one_batch_with_vanilla_yield(self):
        for item, (inputs, output, needs_table) in WorkstationWorld._WORKSTATION_RECIPES.items():
            with self.subTest(item=item):
                blocks = {(0, 64, 2): "crafting_table"} if needs_table else {}
                world = WorkstationWorld(blocks=blocks, items=inputs)
                ex, state = world.session()
                drive(craft_recipe(ex, state, item), ex)
                self.assertEqual(state.count(item), output)
                self.assertTrue(all(state.count(name) == 0 for name in inputs))

    def test_cure_zombie_villager_happy_path_env_blocked_and_missing_items(self):
        world = WorkstationWorld(items={"splash_potion": 1, "golden_apple": 1}, item_meta={"splash_potion": {"potion": "weakness"}}, entities=[{"id": 202, "name": "zombie_villager", "type": "zombie_villager", "pos": [2.5, 64.0, 0.5]}])
        ex, state = world.session()
        before, skill = dict(world.items), CureZombieVillager()
        drive(skill, ex, state)
        self.assertLess(ex.acts.index("use_item"), ex.acts.index("interact"))
        self.assertEqual([c["target"] for m, c in world.calls if m == "use_item"][0], {"entity_id": 202})
        self.assertEqual([(c["entity_id"], c["item"]) for m, c in world.calls if m == "interact"][0], (202, "golden_apple"))
        self.assertEqual((state.count("golden_apple"), skill.verify_done(state, before)), (0, ""))

        with self.assertRaises(EnvBlocked) as caught:
            drive(CureZombieVillager(), *WorkstationWorld(items={"splash_potion": 1, "golden_apple": 1}, item_meta={"splash_potion": {"potion": "weakness"}}, entities=[]).session())
        self.assertEqual((caught.exception.missing_predicate, caught.exception.wake_on), ("zombie_villager", "night"))

        for items in ({"golden_apple": 1}, {"splash_potion": 1}):
            with self.subTest(items=items):
                with self.assertRaises(Replan):
                    drive(CureZombieVillager(), *WorkstationWorld(items=items, item_meta={"splash_potion": {"potion": "weakness"}}).session())

    def test_brew_potion_weakness_splash_and_village_anchor_fallback(self):
        # 1) weakness_splash refuses to start / raises Replan without gunpowder
        w_no_gp = WorkstationWorld(blocks={(2, 64, 0): "brewing_stand"}, items={"blaze_powder": 1, "potion": 1, "fermented_spider_eye": 1}, item_meta={"potion": {"potion": "water"}})
        ex0, st0 = w_no_gp.session()
        s0 = BrewPotion(recipe="weakness_splash")
        self.assertFalse(s0.can_start(st0))
        with self.assertRaises(Replan):
            drive(s0, ex0, st0)

        # 2) No local crafting table: use the remote village stand and make only fuel.
        remote_blocks = {(x, 63, z): "stone" for x in range(85) for z in range(-4, 5)}
        remote_blocks[(81, 64, 0)] = "brewing_stand"
        w_remote = WorkstationWorld(
            blocks=remote_blocks,
            items={"blaze_rod": 2, "cobblestone": 3, "potion": 1, "fermented_spider_eye": 1, "gunpowder": 1},
            item_meta={"potion": {"potion": "water"}},
        )
        ex1, st1 = w_remote.session()
        memo_for(st1).record_landmark("village", (80, 64, 0), dimension="overworld")
        before1, s1 = dict(w_remote.items), BrewPotion(recipe="weakness_splash", radius=24)
        s1._sleep_fn = lambda _: None
        self.assertTrue(s1.can_start(st1))
        drive(s1, ex1, st1)
        self.assertEqual(st1.count("splash_potion"), 1)
        self.assertEqual(s1.verify_done(st1, before1), "")
        self.assertEqual((st1.count("blaze_rod"), st1.count("cobblestone"), st1.count("blaze_powder")), (1, 3, 1))
        self.assertTrue(any(m == "move_to" and c["pos"] and c["pos"][0] >= 78.0 for m, c in w_remote.calls))

        # 3) Already holding weakness potion + gunpowder -> skips fermented_spider_eye and converts to splash directly
        w_stage2 = WorkstationWorld(
            blocks={(2, 64, 0): "brewing_stand"},
            items={"blaze_powder": 1, "potion": 1, "gunpowder": 1},
            item_meta={"potion": {"potion": "weakness"}},
        )
        ex2, st2 = w_stage2.session()
        before2, s2 = dict(w_stage2.items), BrewPotion(recipe="weakness_splash")
        s2._sleep_fn = lambda _: None
        self.assertEqual(BrewPotion.blocked(st2), "")
        self.assertTrue(s2.can_start(st2))
        drive(s2, ex2, st2)
        self.assertEqual(st2.count("splash_potion"), 1)
        self.assertEqual(s2.verify_done(st2, before2), "")

    def test_trade_and_cure_zombie_villager_craft_golden_apple_and_village_anchor_fallback(self):
        remote_blocks = {(x, 63, z): "stone" for x in range(86) for z in range(-4, 5)}

        # 1) TradeVillager navigates to known village anchor when none nearby
        w_tr = WorkstationWorld(
            blocks=remote_blocks,
            items={"emerald": 5},
            entities=[{"id": 301, "name": "villager", "type": "villager", "pos": [82.5, 64.0, 0.5]}],
            merchant_options=_merchant_opts(),
        )
        w_tr.st.update(is_day=True, time_of_day=6000)
        ex_tr, st_tr = w_tr.session()
        memo_for(st_tr).record_landmark("village", (80, 64, 0), dimension="overworld")
        before_tr, sk_tr = dict(w_tr.items), TradeVillager(radius=32)
        drive(sk_tr, ex_tr, st_tr)
        self.assertEqual(sk_tr.verify_done(st_tr, before_tr), "")
        self.assertTrue(any(m == "move_to" and c["pos"] and c["pos"][0] >= 78.0 for m, c in w_tr.calls))

        # 2) CureZombieVillager crafts golden_apple (8 gold_ingot + 1 apple) & navigates to village anchor
        cure_blocks = {**remote_blocks, (81, 64, 0): "crafting_table"}
        w_cure = WorkstationWorld(
            blocks=cure_blocks,
            items={"splash_potion": 1, "gold_ingot": 8, "apple": 1},
            item_meta={"splash_potion": {"potion": "weakness"}},
            entities=[{"id": 302, "name": "zombie_villager", "type": "zombie_villager", "pos": [82.5, 64.0, 0.5]}],
        )
        ex_c, st_c = w_cure.session()
        memo_for(st_c).record_landmark("village", (80, 64, 0), dimension="overworld")
        self.assertEqual(CureZombieVillager.blocked(st_c), "")
        before_c, sk_c = dict(w_cure.items), CureZombieVillager(radius=32)
        drive(sk_c, ex_c, st_c)
        self.assertIn("craft", ex_c.acts)
        self.assertEqual((st_c.count("gold_ingot"), st_c.count("apple"), st_c.count("golden_apple")), (0, 0, 0))
        self.assertEqual(sk_c.verify_done(st_c, before_c), "")
        self.assertTrue(any(m == "move_to" and c["pos"] and c["pos"][0] >= 78.0 for m, c in w_cure.calls))
