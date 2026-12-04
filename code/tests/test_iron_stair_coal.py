"""Mandatory stair cuts and optional fuel recovery are separate actions."""
import unittest

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.testing import GridWorld, drive
from tests.test_iron import ProspectingWorld


class StairCoalWorld(ProspectingWorld):
    def __init__(self, *, fuel=None, lower_cut="stone", floor="stone", move_error=None,
                 second_step=False, first_receipt=None, changed_support=False):
        # End the search on an exposed iron sighting outside in-place sweep reach.
        ore = (7, 62, 0) if second_step else (6, 63, 0)
        blocks = {
            (1, 65, 0): "coal_ore", (1, 64, 0): "deepslate_coal_ore",
            (1, 63, 0): lower_cut, (1, 62, 0): "stone",
            (1, 62, 1): floor, (1, 62, -1): floor, ore: "iron_ore",
        }
        if second_step:
            blocks.update({(2, 64, 0): "stone", (2, 63, 0): "stone",
                           (2, 62, 0): "coal_ore", (2, 61, 0): "stone"})
        super().__init__(items={"stone_pickaxe": 2, **(fuel or {})}, blocks=blocks,
                         exposed_after={ore: (2, 62, 0) if second_step else (1, 63, 0),
                                        (1, 63, 0): (1, 64, 0)})
        for z in (-1, 1):
            del self.blocks[(1, 63, z)]
        self.st["held"] = {"name": "stone_pickaxe"}
        self.move_error = move_error
        self.first_receipt = first_receipt or {}
        self.changed_support = changed_support
        self.cuts = []
        self.pickups = []
        self.drops = []
        self.ore = ore

    def dig(self, pos, collect=True, *, stop_on=None):
        receipt = GridWorld.dig(self, pos, collect=False, stop_on=stop_on)
        ore = receipt["dug"]
        self.cuts.append((ore, collect, stop_on))
        if collect:
            drop = {"coal_ore": "coal", "deepslate_coal_ore": "coal", "iron_ore": "raw_iron"}.get(ore, ore)
            self.items[drop] = self.items.get(drop, 0) + 1
        elif ore in ("coal_ore", "deepslate_coal_ore"):
            # Fixed entity snapshots for collection; no simulated item physics.
            z = (1.5, -0.5)[len(self.drops) % 2]
            self.drops.append({"id": len(self.drops) + 1, "name": "item", "item": "coalx1",
                               "pos": [1.5, 63.0, z]})
        if len(self.cuts) == 1:
            if self.changed_support:
                del self.blocks[(1, 62, 0)]
            receipt.update(self.first_receipt)
        return receipt

    def get_entities(self, radius=32, types=None):
        return {"entities": self.drops}

    def move_to(self, *args, pos=None, entity_id=None, **kwargs):
        target = pos if entity_id is None else next(d["pos"] for d in self.drops if d["id"] == entity_id)
        if target and target[2] != 0.5:
            self.pickups.append((list(self.st["pos"]), self.st["on_ground"], len(self.cuts), kwargs.get("stop_on")))
            if self.move_error:
                raise self.move_error
            self.items["coal"] = self.items.get("coal", 0) + 1
        return super().move_to(*args, pos=target, **kwargs)


class IronStairCoalTests(unittest.TestCase):
    def prospect(self, world):
        ex, state = world.session()
        found = []

        def run():
            found.extend((yield from SmeltIron(count=1)._prospect(ex, state, _OreExclusions(), in_reach_only=False)))

        drive(run(), ex)
        return found, state

    def test_cuts_both_coal_variants_in_place_before_one_dry_pickup(self):
        world = StairCoalWorld(lower_cut="iron_ore")
        _, state = self.prospect(world)
        self.assertEqual([(ore, collect) for ore, collect, _ in world.cuts], [
            ("coal_ore", False), ("deepslate_coal_ore", False), ("iron_ore", True),
        ])
        self.assertEqual(world.pickups, [([1.5, 63.0, 0.5], True, 3, ("hurt", "death"))])
        self.assertEqual((state.count("coal"), state.count("raw_iron")), (1, 1))

    def test_no_detour_with_fuel_or_without_dry_supported_pickup_cell(self):
        for options in ({"fuel": {"coal": 1}}, {"fuel": {"oak_planks": 1}},
                        {"floor": "air"}, {"floor": "water"}):
            with self.subTest(options=options):
                world = StairCoalWorld(**options)
                found, _ = self.prospect(world)
                self.assertEqual(found, [list(world.ore)])
                self.assertEqual(world.pickups, [])
                self.assertFalse(any(collect for _, collect, _ in world.cuts))

    def test_failed_pickup_is_not_retried_even_after_another_coal_cut(self):
        world = StairCoalWorld(second_step=True, move_error=ApiError("path_not_found", "no route"))
        found, state = self.prospect(world)
        self.assertEqual(found, [list(world.ore)])
        self.assertEqual(len(world.pickups), 1)
        self.assertEqual(state.pos, [2.5, 62.0, 0.5])
        self.assertEqual(state.count("coal"), 0)

    def test_insufficient_tier_does_not_break_a_bonus_ore(self):
        world = StairCoalWorld(lower_cut="diamond_ore")
        with self.assertRaises(Replan):
            self.prospect(world)
        self.assertEqual(world.blocks[(1, 63, 0)], "diamond_ore")
        self.assertEqual(world.pickups, [])

    def test_support_change_or_hurt_receipt_stops_before_more_cuts_or_pickup(self):
        for options in ({"changed_support": True}, {"first_receipt": {"interrupted_by": "hurt"}}):
            with self.subTest(options=options):
                world = StairCoalWorld(**options)
                with self.assertRaises(Replan):
                    self.prospect(world)
                self.assertEqual(world.cuts, [("coal_ore", False, ("hurt", "death"))])
                self.assertEqual(world.pickups, [])
