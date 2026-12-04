"""Post-iron redstone advancements from inventory rather than pre-crafted machines."""
from collections import Counter
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, survival_readiness_multiplier
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.lodestone import AttuneLodestone
from mcagent.skills.recipes import RECIPES
from mcagent.skills.t4_quick_exploits import CrafterChain
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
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
_RAW_CRAFTER_MATERIALS = {"iron_ingot": 15, "redstone": 6, "cobblestone": 15, "oak_log": 6, "iron_pickaxe": 1}
_CRAFTER_NO_SPARE_WOOD = {
    **_RAW_CRAFTER_MATERIALS, "oak_log": 0, "oak_planks": 16, "stick": 1,
}
_ASSEMBLY_MATERIALS = dict(Counter(_GRID), crafter=1, hopper=1, lever=1, iron_pickaxe=1)


class RedstoneWorld(WaveAWorld):
    def __init__(self, items, blocks=None, *, power_works=True):
        super().__init__(items=items, blocks={**_flat(-4, 4, -4, 4, y=63), **(blocks or {})})
        self.power_works = power_works
        self.grid = []
        self.hopper_pending = []
        self.hopper_empty_on_view = 1
        self.hopper_views = 0
        self.furnace_slots = Counter()
        self.bound = None
        self.on_craft = self.craft_recipe
        self.on_window_act = self.apply_window
        self.on_window_view = self.view_window
        self.on_interact = self.activate
        self.on_dig = self.release_machine_contents

    def release_machine_contents(self, world, pos, collect):
        kind = self.blocks.get(tuple(pos))
        if kind in ("hopper", "crafter"):
            contents = self.hopper_pending if kind == "hopper" else self.grid
            if collect:
                for item in contents:
                    self.items[item] = self.items.get(item, 0) + 1
            contents.clear()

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
        stacks = [{"name": name, "count": min(64, count - start)}
                  for name, count in self.items.items() for start in range(0, count, 64)]
        result["items"] = [{**stack, "slot": slot} for slot, stack in enumerate(stacks)]
        result["empty_slots"] = max(0, 36 - len(stacks))
        return result

    def hopper_window(self):
        return {"window": "hopper", "sections": {"container": [
            {"name": item, "count": qty} for item, qty in Counter(self.hopper_pending).items()
        ]}}

    def view_window(self, world, target):
        kind = self.blocks[tuple(target["pos"])]
        if kind == "hopper":
            self.hopper_views += 1
            if self.hopper_empty_on_view is not None and self.hopper_views >= self.hopper_empty_on_view:
                self.grid.extend(self.hopper_pending)
                self.hopper_pending.clear()
            return self.hopper_window()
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
                    assert not self.hopper_pending, "上一批投料仍在漏斗"
                    self.hopper_pending.extend([item] * qty)
                    self.hopper_views = 0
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
        return {"done": done, "window": self.hopper_window() if kind == "hopper" else self.view_window(self, target)}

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
        world = RedstoneWorld(_RAW_CRAFTER_MATERIALS)
        ex, state = world.session()
        self.assertEqual(CrafterChain.blocked(state), "")
        self.assertIn(("iron_ingot", 15, "consume"), CrafterChain.material_plan({}, state))
        with patch("time.sleep"):
            drive(CrafterChain(), ex, state)
        self.assertIn({"id": _CRAFTER_ADV, "status": "completed"}, world.adv_snapshot["advancements"])
        self.assertEqual({k: world.items[k] for k in ("iron_ingot", "redstone", "cobblestone", "crafter", "hopper", "lever")},
                         {"iron_ingot": 0, "redstone": 0, "cobblestone": 0, "crafter": 2, "hopper": 1, "lever": 1})

    def test_crafter_borrows_known_table_outside_local_scan(self):
        table, blocked = (32, 64, 0), (21, 64, 0)
        for camp in (False, True):
            with self.subTest(camp=camp):
                world = RedstoneWorld(_CRAFTER_NO_SPARE_WOOD, {
                    **_flat(0, 36, -4, 4), table: "crafting_table", blocked: "crafting_table",
                    (5, 64, 3): "oak_log",
                })
                world.st["is_day"] = True
                ex, state = world.session()
                memo = memo_for(state)
                if camp:
                    memo.set_camp(table, crafting_table=table)
                else:
                    memo.record_station("crafting_table", table)
                memo.record_station("crafting_table", blocked)
                memo.mark_unreachable(blocked, category="station", error_code="window_timeout")
                with patch("time.sleep"):
                    drive(CrafterChain(), ex, state)
                self.assertIn({"id": _CRAFTER_ADV, "status": "completed"}, world.adv_snapshot["advancements"])
                self.assertGreater(world.st["pos"][0], 28)
                self.assertEqual(world.blocks[table], "crafting_table")
                self.assertEqual(world.blocks[5, 64, 3], "oak_log")
                self.assertFalse(any(op == "place" and req["item"] == "crafting_table"
                                     for op, req in world.calls))

    def test_crafter_harvests_one_log_and_reclaims_portable_table(self):
        for stale_table in (False, True):
            with self.subTest(stale_table=stale_table):
                table = (20, 64, 0)
                log = (22, 64, 2) if stale_table else (10, 64, 0)
                world = RedstoneWorld(_CRAFTER_NO_SPARE_WOOD, {**_flat(0, 27, -4, 4), log: "oak_log"})
                world.st["is_day"] = True
                world.passive_dig_drops = frozenset({"crafting_table"})
                ex, state = world.session()
                if stale_table:
                    world.blocks[table] = "crafting_table"
                    memo_for(state).record_station("crafting_table", table)

                    def remove_table_on_approach(w, *, pos, **_):
                        if pos and pos[0] >= 16:
                            w.blocks.pop(table, None)

                    world.on_move_to = remove_table_on_approach
                with patch("time.sleep"):
                    drive(CrafterChain(), ex, state)
                self.assertIn({"id": _CRAFTER_ADV, "status": "completed"}, world.adv_snapshot["advancements"])
                self.assertEqual([req["pos"] for op, req in world.calls if op == "dig"].count(list(log)), 1)
                self.assertEqual([req["count"] for op, req in world.calls
                                  if op == "craft" and req["item"] == "oak_planks"], [1])
                self.assertNotIn("crafting_table", world.blocks.values())
                self.assertEqual(world.items["crafting_table"], 1)
                self.assertNotIn(table, memo_for(state).stations("crafting_table"))

    def test_crafter_does_not_fetch_wood_or_travel_when_unsafe(self):
        table, log = (32, 64, 0), (10, 64, 0)
        for status in ({"is_day": False}, {"is_day": True, "in_water": True}):
            with self.subTest(status=status):
                world = RedstoneWorld(_CRAFTER_NO_SPARE_WOOD, {
                    **_flat(0, 36, -4, 4), table: "crafting_table", log: "oak_log",
                })
                world.st.update(status)
                ex, state = world.session()
                memo_for(state).record_station("crafting_table", table)
                with self.assertRaises(EnvBlocked) as ctx:
                    drive(CrafterChain(), ex, state)
                self.assertEqual(ctx.exception.searched_volume, "半径 48 格已知工作台与 16 格原木")
                self.assertFalse(any(op in {"move_to", "dig", "craft"} for op, _ in world.calls))

    def test_crafter_frees_full_bag_before_spending_materials(self):
        world = RedstoneWorld({**_RAW_CRAFTER_MATERIALS, "cobblestone": 143, "dirt": 320, "diamond": 24 * 64})
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)
        with patch("time.sleep"):
            drive(CrafterChain(), ex, state)
        actions = [(op, req["item"], req["count"]) for op, req in world.calls if op in ("drop", "craft")]
        drops = [row for row in actions[:2] if row[0] == "drop"]
        self.assertCountEqual(drops, [("drop", "dirt", 304), ("drop", "cobblestone", 79)])
        self.assertIn({"id": _CRAFTER_ADV, "status": "completed"}, world.adv_snapshot["advancements"])

    def test_crafter_blocks_until_inventory_changes_if_all_slots_are_needed(self):
        world = RedstoneWorld({**_RAW_CRAFTER_MATERIALS, "diamond": 31 * 64})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as ctx:
            drive(CrafterChain(), ex, state)
        self.assertEqual((ctx.exception.missing_predicate, ctx.exception.wake_on),
                         ("crafter_bag_space", "inventory_changed"))
        self.assertFalse(any(op in ("craft", "place") for op, _ in world.calls))

    def test_crafter_waits_for_slow_hopper_batches(self):
        for empty_on in (6, 7):
            with self.subTest(empty_on=empty_on):
                world = RedstoneWorld(_ASSEMBLY_MATERIALS)
                world.hopper_empty_on_view = empty_on
                ex, state = world.session()
                with patch("time.sleep"):
                    drive(CrafterChain(), ex, state)
                self.assertIn({"id": _CRAFTER_ADV, "status": "completed"}, world.adv_snapshot["advancements"])

    def test_crafter_hopper_timeout_recovers_assembly_only_at_original_site(self):
        for changed in (None, "pos", "dimension"):
            with self.subTest(changed=changed):
                world = RedstoneWorld(_ASSEMBLY_MATERIALS)
                world.hopper_empty_on_view = None

                def stuck_window(w, target):
                    if changed == "pos":
                        w.st["pos"] = [1.5, 64.0, 0.5]  # Still close enough to dig.
                    if changed == "dimension":
                        w.st["dimension"] = "the_nether"
                    return w.view_window(w, target)

                world.on_window_view = stuck_window
                ex, state = world.session()
                with patch("time.sleep"), self.assertRaisesRegex(Replan, "漏斗.*超时"):
                    drive(CrafterChain(), ex, state)
                placed = [tuple(req["pos"]) for op, req in world.calls if op == "place"]
                dug = [tuple(req["pos"]) for op, req in world.calls if op == "dig"]
                self.assertFalse(any(op == "interact" for op, _ in world.calls))
                if changed is None:
                    self.assertEqual(dug, placed[::-1])
                    self.assertEqual(world.items, _ASSEMBLY_MATERIALS)
                else:
                    self.assertEqual(dug, [])

    def test_crafter_recovers_after_failed_window_action(self):
        world = RedstoneWorld(_ASSEMBLY_MATERIALS)

        def fail_view(w, target):
            raise ApiError("no_window", "漏斗窗口未打开")

        world.on_window_view = fail_view
        ex, state = world.session()
        with patch("time.sleep"), self.assertRaisesRegex(Replan, "no_window"):
            drive(CrafterChain(), ex, state)
        self.assertEqual(world.items, _ASSEMBLY_MATERIALS)
        self.assertTrue({"crafter", "hopper"}.isdisjoint(world.blocks.values()))

    def test_crafter_picks_up_late_output_even_if_advancement_is_already_visible(self):
        world = RedstoneWorld(_ASSEMBLY_MATERIALS)
        drop = {"id": 20, "type": "item", "name": "item", "item": "crafter", "pos": [2.5, 64.0, 2.5]}
        output_scans = 0

        def power(w, pos, entity_id, item):
            receipt = w.activate(w, pos, entity_id, item)
            w.items["crafter"] -= 1  # Output is still an entity, not in the bag.
            return receipt

        def get_entities(radius=32, types=None):
            nonlocal output_scans
            if types == ["item"]:
                output_scans += 1
            return {"entities": [drop] if types == ["item"] and output_scans >= 5 else []}

        def pick_up(w, *, entity_id, **_):
            if entity_id == drop["id"]:
                w.items["crafter"] += 1
                w.st["pos"] = drop["pos"]
                return {"pos": drop["pos"]}

        world.on_interact = power
        world.on_move_to = pick_up
        ex, state = world.session()
        with patch("time.sleep"), patch.object(world, "get_entities", side_effect=get_entities):
            drive(CrafterChain(), ex, state)
        self.assertEqual(world.items["crafter"], 2)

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
                        self.assertNotIn("crafter", world.blocks.values())
                        self.assertEqual(world.items["crafter"], 1)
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
