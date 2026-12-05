import unittest
from unittest.mock import patch

from mcagent.skills.lava_expedition import _Expedition, _REPAIR_RESERVE
from mcagent.skills.testing import drive
from test_lava_expedition import BankWorld


class PickWorld(BankWorld):
    def __init__(self):
        super().__init__(source_x=48, uses=40, cobblestone=64)
        self.items.update(stick=8, crafting_table=1)
        self.backup = {}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv["items"]:
            if row["name"] in self.backup:
                row["durability"] = [self.backup[row["name"]], 2000]
        return inv

    def add_backup(self, name, uses):
        self.items[name] = 1
        self.backup[name] = uses
        self.held = name


class LavaExpeditionUseIronPickTests(unittest.TestCase):
    start = (0, -20, 0)
    step = (1, -20, 0)
    exit_uses = 10

    def start_trip(self, world):
        ex, state = world.start_expedition()
        state.set_sealed_shelter({"kind": "dig2", "dim": "overworld", "pos": self.start,
                                  "cap": (0, -18, 0), "exit_pick_uses": self.exit_uses})
        trip = _Expedition(ex, state, state.st, bucket=True)
        trip.prepare_budget(self.start, world.source)
        return trip

    def test_high_tier_backup_keeps_iron_available_for_horizontal_cuts(self):
        for pick in ("diamond_pickaxe", "netherite_pickaxe"):
            with self.subTest(pick=pick):
                world = PickWorld()
                world.add_backup(pick, self.exit_uses + _REPAIR_RESERVE)
                trip = self.start_trip(world)
                self.assertFalse(trip.reserve_iron)
                self.assertIn("iron_pickaxe", trip._retreat_budget(0, 2))
                with patch.object(world, "dig", wraps=world.dig) as dig:
                    drive(trip._try_step(self.start, self.step, world.source, protected=lambda _: False,
                                         trail_len=0, surface=False), trip.ex)
                self.assertEqual([call.kwargs.get("tool") for call in dig.call_args_list],
                                 ["iron_pickaxe", "iron_pickaxe"])

    def test_retreat_budget_rechecks_backup_against_exit_and_repair_reserve(self):
        world = PickWorld()
        threshold = self.exit_uses + _REPAIR_RESERVE
        world.add_backup("diamond_pickaxe", threshold - 1)
        trip = self.start_trip(world)
        self.assertNotIn("iron_pickaxe", trip._retreat_budget(0, 2))

        world.add_backup("diamond_pickaxe", threshold)
        trip.state.invalidate_inventory()
        trip.state.refresh_inventory(trip.ex.client)
        self.assertIn("iron_pickaxe", trip._retreat_budget(0, 2))
