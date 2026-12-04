"""Prevent a newly full bag from turning exposed ore into abandoned drops."""
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills.iron import SmeltIron, _session_excluded_for
from mcagent.skills.ore_ledger import mine_reachable_ores_and_record
from mcagent.skills.ore_tunnel import approach_short_ore
from mcagent.skills.testing import drive
from test_iron_mine_resume import IronPickupCapacityWorld
from test_iron_short_tunnel import TunnelWorld
from test_ore_ledger_long_mine import TripWorld


class BagCapacity:
    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        rows = []
        for stack in inv["items"]:
            for start in range(0, stack["count"], 64):
                rows.append({**stack, "count": min(64, stack["count"] - start), "slot": len(rows)})
        return {**inv, "items": rows, "empty_slots": 36 - len(rows)}

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", {"item": item}))
        self.items[item] -= count
        return {"inventory": self.inventory()}

    def iron_fits(self):
        return self.inventory()["empty_slots"] > 0 or self.items.get("raw_iron", 0) % 64 != 0


class FullTripWorld(BagCapacity, TripWorld):
    def dig(self, pos, collect=True, *, stop_on=None):
        room = self.iron_fits()
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "iron_ore" and not room:
            self.items["raw_iron"] -= 1
            result["gained"] = {}
        return result


class FullTunnelWorld(BagCapacity, TunnelWorld):
    def _can_pickup(self, cell):
        return self.iron_fits() and super()._can_pickup(cell)


class IronPickupSpaceTests(unittest.TestCase):
    def setUp(self):
        zones = patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])
        zones.start()
        self.addCleanup(zones.stop)

    def test_long_trip_clears_bag_that_filled_after_departure(self):
        world = FullTripWorld(items={"stone_pickaxe": 1, "cobblestone": 640, "dirt": 64, "copper_ingot": 23 * 64}, y=16)
        ore = (1, 16, 0)
        world.blocks[ore] = "iron_ore"
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 1)
        skill = SmeltIron(count=1)
        skill._begin_trip(ex, state, state.st, target=1)
        world.items["dirt"] += 40  # Loot from earlier development of the shaft occupies the last slot.
        drive(skill._collect_long(ex, state, _session_excluded_for(world, state)), ex)
        self.assertEqual([s for s, _ in world.calls if s in ("drop", "dig")], ["drop", "drop", "dig"])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_short_tunnel_clears_before_breaking_iron(self):
        world = FullTunnelWorld()
        world.items.update(cobblestone=640, dirt=104, copper_ingot=23 * 64)
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)
        steps = drive(approach_short_ore(ex, state, world.ore, "iron_ore", excluded=()), ex)
        ore_actions = [s["op"] for s in steps if s["op"] == "drop" or s.get("reason") == "short_ore_vein"]
        self.assertEqual(ore_actions, ["drop", "drop", "dig", "dig"])
        self.assertEqual(state.count("raw_iron"), 2)
        self.assertFalse(world.drops)

    def test_ledger_mines_with_one_slot_when_no_second_slot_can_be_freed(self):
        ore = (1, 64, 0)
        world = IronPickupCapacityWorld({ore: "iron_ore"}, copper_stacks=32, junk={"tuff": 64})
        ex, state = world.session()
        steps = drive(mine_reachable_ores_and_record(
            ex, state, blocks=[{"name": "iron_ore", "pos": ore}],
        ), ex)
        self.assertEqual([s["op"] for s in steps if s["op"] in ("drop", "dig")], ["drop", "dig"])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_full_bag_does_not_drop_junk_on_unverified_support(self):
        ore = (1, 64, 0)
        world = IronPickupCapacityWorld({ore: "iron_ore", (0, 63, 0): "water"}, copper_stacks=32,
                                        junk={"tuff": 64})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(mine_reachable_ores_and_record(
                ex, state, blocks=[{"name": "iron_ore", "pos": ore}],
            ), ex)
        self.assertNotIn("drop", ex.acts)
        self.assertEqual(world.blocks[ore], "iron_ore")

    def test_ledger_allows_one_merge_then_leaves_remaining_ore_when_full(self):
        first, second = (1, 64, 0), (2, 64, 0)
        for short_steps in (False, True):
            with self.subTest(short_steps=short_steps):
                world = IronPickupCapacityWorld(dict.fromkeys((first, second), "iron_ore"), copper_stacks=32,
                                                raw_iron=63)
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(mine_reachable_ores_and_record(
                        ex, state, blocks=[{"name": "iron_ore", "pos": p} for p in (first, second)],
                        allow_step=short_steps,
                    ), ex)
                self.assertEqual(blocked.exception.missing_predicate, "iron_pickup_space")
                self.assertEqual(blocked.exception.wake_on, "inventory_changed")
                self.assertEqual(state.count("raw_iron"), 64)
                self.assertEqual(world.blocks[second], "iron_ore")
                self.assertNotIn("drop", ex.acts)

    def test_reabsorbed_junk_blocks_before_any_ore_break(self):
        ore = (1, 64, 0)
        world = IronPickupCapacityWorld({ore: "iron_ore"}, copper_stacks=32, junk={"tuff": 64})
        ex, state = world.session()
        with patch.object(world, "drop", return_value={"inventory": world.inventory()}) as drop:
            for _ in range(2):  # The first drop is reabsorbed, the second attempt observes pickup backoff.
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(mine_reachable_ores_and_record(
                        ex, state, blocks=[{"name": "iron_ore", "pos": ore}], allow_step=True,
                    ), ex)
                self.assertEqual(blocked.exception.wake_on, "inventory_changed")
            drop.assert_called_once()
        self.assertEqual(world.blocks[ore], "iron_ore")
        self.assertNotIn("dig", ex.acts)
