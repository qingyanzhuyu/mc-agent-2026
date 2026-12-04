"""C-651: supply and execute a strider ride without chest loot."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, survival_readiness_multiplier
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.recipes import craft_recipe
from mcagent.skills.t4_strider_and_trident import RideStriderBoost
from mcagent.skills.testing import drive
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for
from test_stage3_wave_d import WaveDWorld, _flat

_ADV = "minecraft:nether/ride_strider"
_MATERIALS = {"leather": 3, "iron_ingot": 1, "fishing_rod": 1, "crafting_table": 1}


class StriderSupplyWorld(WaveDWorld):
    passive_dig_drops = frozenset({"crafting_table"})

    recipes = {
        "warped_planks": ({"warped_stem": 1}, 4, False),
        "stick": ({"warped_planks": 2}, 4, False),
        "fishing_rod": ({"stick": 3, "string": 2}, 1, True),
        "saddle": ({"leather": 3, "iron_ingot": 1}, 1, True),
        "warped_fungus_on_a_stick": ({"fishing_rod": 1, "warped_fungus": 1}, 1, False),
    }

    def __init__(self, *, items, blocks=None, dimension="minecraft:the_nether", strider_x=2.5):
        super().__init__(
            dimension=dimension, items=items, blocks=blocks,
            entities=[{"id": 7, "name": "strider", "pos": [strider_x, 64.0, 0.5], "saddled": False}],
        )
        self.stick_damage = 0
        self.on_interact = self.ride
        self.on_use_item = self.boost

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for stack in (*inv["items"], inv.get("held") or {}):
            if stack.get("name") == "warped_fungus_on_a_stick":
                stack["durability_used"] = self.stick_damage
        return inv

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        inputs, qty, table = self.recipes[item]
        if table and not any(name == "crafting_table" and math.dist(self.st["pos"], (x + .5, y, z + .5)) < 3.5
                             for (x, y, z), name in self.blocks.items()):
            raise ApiError("need_crafting_table", item)
        if any(self.items.get(name, 0) < units * count for name, units in inputs.items()):
            raise ApiError("missing_ingredients", item)
        for name, units in inputs.items():
            self._consume_item(name, units * count)
        self._add_item(item, qty * count)
        return {"crafted": item, "gained": qty * count, "used_table": table}

    @staticmethod
    def ride(world, *, entity_id, item, **_):
        strider, = world.entities
        if entity_id != strider["id"] or not world.items.get("warped_fungus_on_a_stick"):
            raise ApiError("cannot_interact", "missing ride prerequisites")
        if item == "saddle":
            world._consume_item(item)
            strider["saddled"] = True
            return {"used": {item: 1}}
        if not strider.get("saddled"):
            raise ApiError("cannot_interact", "strider is not saddled")
        world.st.update(in_vehicle={"name": "strider", "id": entity_id}, pos=list(strider["pos"]))
        return {"mounted": True}

    @staticmethod
    def boost(world, *, item, **_):
        if not (world.st.get("in_vehicle") and (world.held or {}).get("name") == item):
            raise ApiError("cannot_use", "must hold the steering item while riding")
        world.stick_damage += 1
        world.completed_advs.add(_ADV)
        return {"used": item}


class RideStriderSupplyTests(unittest.TestCase):
    def test_saddle_and_fungus_rod_use_different_crafting_windows(self):
        world = StriderSupplyWorld(items={**_MATERIALS, "warped_fungus": 1})
        ex, state = world.session()
        with self.assertRaises(TempStationUnavailable):
            drive(craft_recipe(ex, state, "saddle"), ex)
        self.assertFalse(ex.acts)
        drive(craft_recipe(ex, state, "warped_fungus_on_a_stick"), ex)
        world.blocks[(1, 64, 0)] = "crafting_table"
        drive(craft_recipe(ex, state, "saddle"), ex)
        self.assertEqual({item: count for item, count in world.items.items() if count}, {
            "saddle": 1, "warped_fungus_on_a_stick": 1, "crafting_table": 1,
        })

    def test_harvest_crafts_saddles_mounts_boosts_and_dismounts(self):
        blocks = _flat(-2, 4, -2, 2, block="warped_nylium")
        blocks[(2, 64, 0)] = "warped_fungus"
        world = StriderSupplyWorld(items=_MATERIALS, blocks=blocks)
        ex, state = world.session()
        skill = RideStriderBoost()
        self.assertEqual(skill.blocked(state), "")
        with patch("mcagent.skills.strider_supply.card_hit") as hit:
            steps = drive(skill, ex, state)
        hits = {call.args[1] for call in hit.call_args_list if call.args[0] == "C-651"}
        self.assertLessEqual({"安全采收诡异菌并确认入包", "用皮革和铁锭自合鞍", "在背包合成诡异菌钓竿"}, hits)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"], ["saddle", "warped_fungus_on_a_stick"])
        ops = [op for op, _ in world.calls]
        self.assertLess(ops.index("dig"), ops.index("craft"))
        self.assertLess(ops.index("craft"), ops.index("interact"))
        self.assertNotIn((2, 64, 0), world.blocks)
        self.assertTrue(world.entities[0]["saddled"])
        self.assertEqual(world.stick_damage, 1)
        self.assertIn(_ADV, world.completed_advs)
        self.assertNotIn("in_vehicle", world.st)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_stale_saddled_landmark_does_not_prevent_self_supplied_saddle(self):
        for remembered, metadata in (((24, 64, 0), {}), ((2, 64, 0), {"saddled": False})):
            with self.subTest(remembered=remembered, metadata=metadata):
                blocks = {**_flat(-2, 4, -2, 2), (1, 64, 0): "crafting_table"}
                world = StriderSupplyWorld(items={**_MATERIALS, "warped_fungus": 1}, blocks=blocks)
                world.entities[0].pop("saddled")
                world.entities[0].update(metadata)
                ex, state = world.session()
                memo_for(state).record_landmark("saddled_strider", remembered, dimension="the_nether")
                drive(RideStriderBoost(), ex, state)
                self.assertIn(_ADV, world.completed_advs)
                self.assertEqual([req["item"] for op, req in world.calls if op == "interact"], ["saddle", None])
                self.assertEqual(state.count("leather"), 0)

    def test_approaches_dry_fungus_and_makes_rod_from_wood(self):
        blocks = _flat(-1, 10, -1, 2, block="netherrack")
        blocks.update({(1, 64, 0): "warped_fungus", (1, 63, 0): "lava", (8, 64, 0): "warped_fungus",
                       (8, 64, 2): "crafting_table"})
        world = StriderSupplyWorld(items={"saddle": 1, "string": 2, "warped_stem": 1}, blocks=blocks, strider_x=9.5)
        ex, state = world.session()
        self.assertEqual(RideStriderBoost.blocked(state), "")
        steps = drive(RideStriderBoost(), ex, state)
        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"],
                         ["warped_planks", "stick", "fishing_rod", "warped_fungus_on_a_stick"])
        self.assertEqual([req["pos"] for op, req in world.calls if op == "dig"], [[8, 64, 0]])
        self.assertFalse(any(op == "place" for op, _ in world.calls))
        self.assertIn(_ADV, world.completed_advs)

    def test_riding_strider_with_fungus_and_rod_crafts_without_a_saddle_or_table(self):
        world = StriderSupplyWorld(items={"fishing_rod": 1, "warped_fungus": 1}, blocks=_flat(-2, 4, -2, 2))
        world.entities[0]["saddled"] = True
        world.st["in_vehicle"] = {"name": "strider", "id": 7}
        ex, state = world.session()
        self.assertEqual(RideStriderBoost.blocked(state), "")
        drive(RideStriderBoost(), ex, state)
        self.assertNotIn("interact", ex.acts)
        self.assertNotIn("place", ex.acts)
        self.assertIn(_ADV, world.completed_advs)
        self.assertNotIn("in_vehicle", world.st)

    def test_unsafe_fungus_does_not_spend_materials(self):
        world = StriderSupplyWorld(items=_MATERIALS, blocks={(-1, 63, 0): "netherrack", (0, 63, 0): "netherrack",
                                                            (2, 64, 0): "warped_fungus", (2, 63, 0): "lava"})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(RideStriderBoost(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.items, _MATERIALS)

    def test_missing_craft_output_stops_before_interactions(self):
        blocks = {**_flat(-2, 4, -2, 2), (1, 64, 0): "crafting_table"}
        world = StriderSupplyWorld(items={**_MATERIALS, "warped_fungus": 1}, blocks=blocks)
        ex, state = world.session()
        with patch.object(world, "craft", return_value={"gained": 1}), self.assertRaises(Replan):
            drive(RideStriderBoost(), ex, state)
        self.assertNotIn("interact", ex.acts)
        self.assertNotIn(_ADV, world.completed_advs)

    def test_priority_only_for_actionable_nether_materials(self):
        goal, prereq = GOAL_MAP["ride_strider"], GOAL_MAP["enter_the_nether"]
        for dimension, items, ready, multiplier in (
            ("nether", _MATERIALS, True, 2.5),
            ("the_nether", {"saddle": 1, "warped_fungus_on_a_stick": 1}, True, 2.5),
            ("nether", {"saddle": 1, "string": 2, "stick": 2}, False, 1.0),
            ("nether", {"leather": 2, "iron_ingot": 1, "fishing_rod": 1}, False, 1.0),
            ("overworld", {**_MATERIALS, "shield": 1}, False, .35),
            ("overworld", {"saddle": 1, "fishing_rod": 1, "warped_fungus": 1}, True, 1.0),
        ):
            with self.subTest(dimension=dimension, items=items):
                _, state = StriderSupplyWorld(items=items, dimension=dimension).session()
                self.assertEqual(not RideStriderBoost.blocked(state), ready)
                self.assertEqual(survival_readiness_multiplier(goal, goal, state, ()), multiplier)
        _, state = StriderSupplyWorld(items=_MATERIALS).session()
        self.assertEqual(survival_readiness_multiplier(prereq, goal, state, ()), 1.0)
