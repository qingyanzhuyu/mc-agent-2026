"""Regression coverage for legacy and v1.3.27 /inventory snapshots."""
import unittest

from mcagent.loop.subgoals import tool_ready
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills.field import equip_item
from mcagent.skills.iron import SmeltIron
from mcagent.skills.iron_trip import trip_picks
from mcagent.skills.items import stack_remaining_durability
from mcagent.skills.pick_budget import total_iron_pick_durability
from mcagent.skills.recipes import _craft_needs_empty_slot
from mcagent.skills.shelter_work import _dig_face
from mcagent.skills.testing import GridWorld, drive


class InventoryWorld(GridWorld):
    def __init__(self, snapshot, *, blocks=None):
        super().__init__(pos=(0.5, 40.0, 0.5), blocks=blocks,
                         items={row["name"]: row["count"] for row in snapshot["items"]})
        self.snapshot = snapshot

    def inventory(self, timeout=10):
        return self.snapshot

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.snapshot["held"] = next(row.copy() for row in self.snapshot["items"] if row["name"] == item)
        return result


class DurabilityCompatibilityTests(unittest.TestCase):
    def test_trip_pick_budget_reads_full_worn_and_legacy_stone_picks(self):
        picks = [
            {"name": "stone_pickaxe", "count": 1, "slot": 36},
            {"name": "stone_pickaxe", "count": 1, "slot": 37, "durability_used": 84},
            {"name": "stone_pickaxe", "count": 1, "slot": 38, "durability": [44, 59], "durability_used": 130},
        ]
        state = State()
        state.set_inventory({"items": picks, "held": picks[0].copy()})
        self.assertEqual(trip_picks(state), (131, 47, 44))
        self.assertEqual(state.inventory["items"][2]["durability"], [44, 59])
        self.assertNotIn("durability", picks[0])
        self.assertNotIn("durability", picks[1])

    def test_equipment_slots_include_copper_armor_and_shield(self):
        armor = {
            "head": {"name": "copper_helmet", "durability_used": 11},
            "chest": {"name": "copper_chestplate"},
            "legs": {"name": "copper_leggings"},
            "feet": {"name": "copper_boots", "durability_used": 1},
        }
        shield = {"name": "shield", "durability_used": 20}
        state = State()
        state.set_inventory({"items": [], "armor": armor, "offhand": shield})
        self.assertEqual([item["durability"] for item in state.inventory["armor"].values()],
                         [[110, 121], [176, 176], [165, 165], [142, 143]])
        self.assertEqual(state.inventory["offhand"]["durability"], [316, 336])
        self.assertNotIn("durability", shield)

    def test_raw_stack_reader_uses_namespace_and_does_not_invent_wear_for_materials(self):
        self.assertEqual(stack_remaining_durability({"name": "minecraft:copper_pickaxe"}), 190)
        self.assertEqual(stack_remaining_durability({"name": "stone_pickaxe", "durability_used": 150}), 0)
        self.assertEqual(stack_remaining_durability({"name": "stone_pickaxe", "durability_used": "?"}), 0)
        self.assertIsNone(stack_remaining_durability({"name": "cobblestone"}))

    def test_trip_guard_uses_new_wear_without_spending_the_exit_reserve(self):
        pick = {"name": "stone_pickaxe", "count": 1, "slot": 36, "durability_used": 84}
        world = InventoryWorld({"items": [pick], "held": pick.copy()}, blocks={(0, 39, 0): "stone"})
        ex, state = world.session()
        skill = SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        drive(skill._trip_guard(ex, state, cuts=1, reserve=46, prepare=False), ex)
        with self.assertRaisesRegex(EnvBlocked, "继续采掘将耗尽返程耐久"):
            drive(skill._trip_guard(ex, state, cuts=2, reserve=46, prepare=False), ex)

    def test_wear_controls_equipping_and_readiness_at_the_threshold(self):
        for used in (230, 231):
            with self.subTest(used=used):
                pick = {"name": "iron_pickaxe", "count": 1, "slot": 36, "durability_used": used}
                ex, state = InventoryWorld({"items": [pick], "held": None}).session()
                self.assertEqual(total_iron_pick_durability(state), 250 - used)
                self.assertEqual(tool_ready(state, "pickaxe", "iron", min_durability=20), used == 230)
                flow = equip_item(ex, state, "iron_pickaxe", min_durability=20)
                if used == 230:
                    self.assertEqual([step["op"] for step in drive(flow, ex)], ["equip"])
                    self.assertEqual(state.inventory["held"]["durability"], [20, 250])
                else:
                    with self.assertRaisesRegex(Replan, "所需耐久"):
                        drive(flow, ex)

    def test_shelter_can_dig_only_above_the_exit_wear_reserve(self):
        cell = (1, 40, 0)
        pick = {"name": "stone_pickaxe", "count": 1, "slot": 36, "durability_used": 129}
        world = InventoryWorld({"items": [pick], "held": pick.copy()}, blocks={cell: "stone"})
        ex, state = world.session()
        info = {"dim": "overworld", "exit_pick_uses": 2}
        with self.assertRaisesRegex(EnvBlocked, "保留出洞用的镐耐久"):
            drive(_dig_face(ex, state, info, cell, collect=True, needs_pick=True), ex)
        self.assertEqual(world.blocks[cell], "stone")
        world.snapshot["held"]["durability_used"] = 128
        state.invalidate_inventory()
        drive(_dig_face(ex, state, info, cell, collect=True, needs_pick=True), ex)
        self.assertNotIn(cell, world.blocks)

    def test_normalized_inventory_can_craft_into_a_partial_stack_when_full(self):
        state = State()
        state.set_inventory({"empty_slots": 0, "items": [
            {"name": "stick", "count": 60, "slot": 36},
            {"name": "oak_planks", "count": 4, "slot": 37},
            {"name": "stone_axe", "count": 1, "slot": 38},
        ]})
        self.assertFalse(_craft_needs_empty_slot("stick", state.inventory))
        self.assertTrue(_craft_needs_empty_slot("wooden_pickaxe", state.inventory))
        self.assertEqual(state.inventory["items"][2]["durability"], [131, 131])
