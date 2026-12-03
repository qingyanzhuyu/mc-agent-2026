"""Post-iron redstone advancements from inventory rather than pre-crafted machines."""
from collections import Counter
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP, survival_readiness_multiplier
from mcagent.runtime import Replan
from mcagent.skills.lodestone import AttuneLodestone
from mcagent.skills.recipes import RECIPES
from mcagent.skills.t4_quick_exploits import CrafterChain
from mcagent.skills.testing import drive
from test_stage3_base_and_wave_a import WaveAWorld, _flat


_RECIPES = {
    "crafting_table": ({"oak_planks": 4}, 1),
    "oak_planks": ({"oak_log": 1}, 4),
    "stick": ({"oak_planks": 2}, 4),
    "chest": ({"oak_planks": 8}, 1),
    "stonecutter": ({"iron_ingot": 1, "stone": 3}, 1),
    "dropper": ({"cobblestone": 7, "redstone": 1}, 1),
    "hopper": ({"iron_ingot": 5, "chest": 1}, 1),
    "crafter": ({"iron_ingot": 5, "crafting_table": 1, "redstone": 2, "dropper": 1}, 1),
    "lever": ({"cobblestone": 1, "stick": 1}, 1),
    "redstone_torch": ({"redstone": 1, "stick": 1}, 1),
    "stone_button": ({"stone": 1}, 1),
    "compass": ({"iron_ingot": 4, "redstone": 1}, 1),
    "stone_bricks": ({"stone": 4}, 4),
    "stone_brick_slab": ({"stone_bricks": 3}, 6),
    "chiseled_stone_bricks": ({"stone_brick_slab": 2}, 1),
    "lodestone": ({"iron_ingot": 1, "chiseled_stone_bricks": 8}, 1),
}
_CRAFTER_ADV = "minecraft:adventure/crafters_crafting_crafters"
_LODESTONE_ADV = "minecraft:adventure/use_lodestone"
_GRID = ["iron_ingot"] * 4 + ["crafting_table", "iron_ingot", "redstone", "dropper", "redstone"]


class RedstoneWorld(WaveAWorld):
    def __init__(self, items, blocks=None, *, power_works=True):
        super().__init__(items=items, blocks={**_flat(-4, 4, -4, 4, y=63), **(blocks or {})})
        self.power_works = power_works
        self.grid = []
        self.furnace_slots = Counter()
        self.bound = None
        self.on_craft = self.craft_recipe
        self.on_window_act = self.apply_window
        self.on_window_view = self.view_window
        self.on_interact = self.activate

    def craft_recipe(self, world, *, item, count):
        if RECIPES[item].requires_table:
            assert "crafting_table" in self.blocks.values(), "3×3 合成时没有已放置工作台"
        ingredients, output = _RECIPES[item]
        for material, qty in ingredients.items():
            assert self.items.get(material, 0) >= qty * count, (item, material, self.items)
            self.items[material] -= qty * count
        self.items[item] = self.items.get(item, 0) + output * count
        return {"crafted": item, "gained": output * count}

    def inventory(self, timeout=10):
        result = super().inventory(timeout=timeout)
        if self.bound:
            for row in [*result["items"], result.get("held") or {}]:
                if row.get("name") == "compass":
                    row["components"] = {"minecraft:lodestone_tracker": {
                        "target": {"pos": list(self.bound), "dimension": "minecraft:overworld"}, "tracked": True,
                    }}
        return result

    def view_window(self, world, target):
        kind = self.blocks[tuple(target["pos"])]
        if kind == "hopper":
            return {"window": "hopper", "sections": {"container": []}}
        if kind == "stonecutter":
            return {"window": "stonecutter", "sections": {"input": [], "output": []}}
        assert kind == "furnace"
        slots = self.furnace_slots
        if slots["input"] and slots["fuel"]:
            slots["output"] += slots["input"]
            slots["input"] = slots["fuel"] = 0
        return {"window": "furnace", "sections": {
            section: [{"name": item, "count": slots[section]}] if slots[section] else []
            for section, item in (("input", "cobblestone"), ("fuel", "coal"), ("output", "stone"))
        }}

    def apply_window(self, world, target, ops):
        pos = tuple(target["pos"])
        kind = self.blocks[pos]
        done = []
        for op in ops:
            if op["op"] == "select":
                continue
            item, qty = op["item"], op["count"]
            if op["op"] == "put":
                assert self.items.get(item, 0) >= qty
                self.items[item] -= qty
                section = op["to"]
                if kind == "hopper":
                    assert self.blocks[pos[0], pos[1] - 1, pos[2]] == "crafter"
                    self.grid.extend([item] * qty)
                elif kind == "furnace":
                    self.furnace_slots[section] += qty
                else:
                    assert kind == "stonecutter" and item == "stone"
                    self.cut_input = qty
                done.append({"op": "put", "moved": {item: qty}, "to": section})
            else:
                section = op["from"]
                if kind == "stonecutter":
                    assert item == "chiseled_stone_bricks" and qty == self.cut_input
                else:
                    assert kind == "furnace" and item == "stone" and self.furnace_slots[section] >= qty
                    self.furnace_slots[section] -= qty
                self.items[item] = self.items.get(item, 0) + qty
                done.append({"op": "take", "took": {item: qty}, "from": section})
        return {"done": done, "window": self.view_window(self, target)}

    def activate(self, world, pos, entity_id, item):
        kind = self.blocks[tuple(pos)]
        if kind == "lodestone":
            assert item == "compass"
            self.bound = tuple(pos)
            advancement = _LODESTONE_ADV
        else:
            assert kind in {"lever", "stone_button"} and "hopper" not in self.blocks.values()
            assert self.grid == _GRID
            if not self.power_works:
                return {"interacted": True}
            self.items["crafter"] += 1
            self.grid.clear()
            advancement = _CRAFTER_ADV
        self.adv_snapshot["advancements"].append({"id": advancement, "status": "completed"})
        return {"interacted": True, "changed": True}


class UnconditionalRedstoneAdvancements(unittest.TestCase):
    def test_vanilla_recipes(self):
        for item in ("stonecutter", "dropper", "hopper", "crafter", "lever", "redstone_torch", "stone_button"):
            with self.subTest(item=item):
                recipe = RECIPES[item]
                self.assertEqual((dict(recipe.ingredients), recipe.output), _RECIPES[item])
                self.assertEqual(recipe.requires_table, item in {"stonecutter", "dropper", "hopper", "crafter"})

    def test_attune_from_furnace_stone(self):
        for cutter in (False, True):
            with self.subTest(cutter=cutter):
                world = RedstoneWorld({"cobblestone": 11 if cutter else 12, "coal": 2, "iron_ingot": 6 if cutter else 5,
                                       "redstone": 1, "iron_pickaxe": 1, "furnace": int(cutter)},
                                      {(2, 64, 0): "crafting_table", **({(-2, 64, 0): "furnace"} if not cutter else {})})
                ex, state = world.session()
                with patch("time.sleep"):
                    steps = drive(AttuneLodestone(), ex, state)
                self.assertTrue(world.bound)
                self.assertTrue(any(row.get("advancement_confirmed") for row in steps if row))
                self.assertEqual(world.items["cobblestone"], 0)
                self.assertEqual(world.items["iron_ingot"], 0)
                self.assertEqual(world.items.get("stonecutter", 0), int(cutter))
                if cutter:
                    self.assertEqual(world.items["furnace"], 1)
                else:
                    self.assertEqual(world.blocks[-2, 64, 0], "furnace")

    def test_crafter_from_raw_materials_without_a_world_table(self):
        world = RedstoneWorld({"iron_ingot": 15, "redstone": 6, "cobblestone": 15, "oak_log": 6, "iron_pickaxe": 1})
        ex, state = world.session()
        self.assertEqual(CrafterChain.blocked(state), "")
        self.assertIn(("iron_ingot", 15, "consume"), CrafterChain.material_plan({}, state))
        with patch("time.sleep"):
            drive(CrafterChain(), ex, state)
        self.assertIn({"id": _CRAFTER_ADV, "status": "completed"}, world.adv_snapshot["advancements"])
        self.assertEqual({k: world.items[k] for k in ("iron_ingot", "redstone", "cobblestone", "crafter", "hopper", "lever")},
                         {"iron_ingot": 0, "redstone": 0, "cobblestone": 0, "crafter": 2, "hopper": 1, "lever": 1})

    def test_crafter_discounts_partial_inputs_and_does_not_count_manual_craft_as_advancement(self):
        for power_works in (True, False):
            with self.subTest(power_works=power_works):
                world = RedstoneWorld({"hopper": 1, "chest": 1, "dropper": 2, "crafting_table": 2,
                                       "iron_ingot": 10, "redstone": 4, "stone": 1, "iron_pickaxe": 1},
                                      {(2, 64, 0): "crafting_table"}, power_works=power_works)
                ex, state = world.session()
                skill = CrafterChain()
                with patch("time.sleep"):
                    if power_works:
                        drive(skill, ex, state)
                    else:
                        with self.assertRaises(Replan):
                            drive(skill, ex, state)
                        self.assertTrue(skill.verify_done(state, {"crafter": 0}))
                self.assertEqual([req["item"] for op, req in world.calls if op == "craft"], ["stone_button", "crafter"])
                self.assertEqual(world.items["chest"], 1)

    def test_goal_readiness_uses_joint_cost_and_only_promotes_the_skill_step(self):
        world = RedstoneWorld({"iron_pickaxe": 1, "iron_ingot": 15, "redstone": 6, "cobblestone": 15,
                               "oak_planks": 22, "coal": 2, "furnace": 1})
        _, state = world.session()
        lodestone, crafter = (GOAL_MAP[name] for name in ("use_lodestone", "crafters_crafting_crafters"))
        self.assertEqual(crafter.tier, "T4")
        for goal, multiplier in ((lodestone, 2.5), (crafter, 3.0)):
            self.assertEqual(goal.prereq_goals, ("iron_tools",))
            self.assertEqual(survival_readiness_multiplier(goal, goal, state, ()), multiplier)
            self.assertEqual(survival_readiness_multiplier(GOAL_MAP["iron_tools"], goal, state, ()), 1.0)
        world.items["redstone"] = 5
        state.set_inventory(world.inventory())
        self.assertTrue(CrafterChain.blocked(state))
        self.assertEqual(survival_readiness_multiplier(crafter, crafter, state, ()), 1.0)
        world.items["coal"] = 0
        world.items["oak_planks"] = 0
        state.set_inventory(world.inventory())
        self.assertEqual(survival_readiness_multiplier(lodestone, lodestone, state, ()), 1.0)
