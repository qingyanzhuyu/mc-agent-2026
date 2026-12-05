"""C-1567：村里交易走到村民面前——开门、挖一格墙、换站位、多次追近、工作站旁等。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import mcagent.skills  # noqa: F401
from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills import t2_workstations
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.t2_workstations import TradeVillager
from mcagent.skills.testing import drive

from test_stage2_workstations import WorkstationWorld, _merchant_opts


def _world(*, entities, blocks=None):
    return WorkstationWorld(
        blocks=blocks, items={"emerald": 1}, merchant_options=[_merchant_opts()[2]], entities=entities,
    )


def _arrive(world, *, pos, **request):
    world.st["pos"] = list(pos)
    return {"pos": list(pos)}


def _ops(records, op):
    return [row for row in records if isinstance(row, dict) and row.get("op") == op]


class MerchantRouteTests(unittest.TestCase):
    def setUp(self):
        _COOLDOWN.clear()
        self.addCleanup(_COOLDOWN.clear)

    def test_closed_door_on_route_is_opened_before_retry(self):
        world = _world(
            entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [5.5, 64.0, 0.5]}],
            blocks={(3, 64, 0): "oak_door", (3, 65, 0): "oak_door"},
        )
        world.queue("move_to", ApiError("path_not_found", "No path to the goal!"), _arrive)
        ex, state = world.session()

        records = drive(TradeVillager(radius=8), ex, state)

        moves = [row["pos"] for row in _ops(records, "move_to")]
        self.assertEqual(moves, [[4.5, 64.0, 0.5], [4.5, 64.0, 0.5]])
        doors = [tuple(call["pos"]) for method, call in world.calls if method == "interact"]
        self.assertEqual(len(doors), 1)
        self.assertIn(doors[0], {(3, 64, 0), (3, 65, 0)})
        self.assertFalse([call for method, call in world.calls if method == "dig"])
        self.assertEqual(state.count("bread"), 6)
        world.assert_exhausted()

    def test_one_wall_block_is_dug_but_beds_are_left_alone(self):
        world = _world(
            entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [5.5, 64.0, 0.5]}],
            blocks={(2, 64, 0): "white_bed", (3, 65, 0): "glass_pane"},
        )
        world.queue("move_to", ApiError("path_not_found", "No path to the goal!"), _arrive)
        ex, state = world.session()

        drive(TradeVillager(radius=8), ex, state)

        digs = [tuple(call["pos"]) for method, call in world.calls if method == "dig"]
        self.assertEqual(digs, [(3, 65, 0)])
        self.assertEqual(world.blocks[(2, 64, 0)], "white_bed")
        self.assertFalse([call for method, call in world.calls if method == "interact"])
        self.assertEqual(state.count("bread"), 6)
        world.assert_exhausted()

    def test_station_and_chest_blocks_are_never_dug(self):
        world = _world(
            entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [5.5, 64.0, 0.5]}],
            blocks={(2, 64, 0): "chest", (3, 64, 0): "barrel", (3, 65, 0): "glass_pane"},
        )
        world.queue("move_to", ApiError("path_not_found", "No path to the goal!"), _arrive)
        ex, state = world.session()

        drive(TradeVillager(radius=8), ex, state)

        digs = [tuple(call["pos"]) for method, call in world.calls if method == "dig"]
        self.assertEqual(digs, [(3, 65, 0)])
        self.assertEqual((world.blocks[(2, 64, 0)], world.blocks[(3, 64, 0)]), ("chest", "barrel"))
        self.assertEqual(state.count("bread"), 6)
        world.assert_exhausted()

    def test_another_merchant_side_is_tried_after_a_failed_route(self):
        world = _world(
            entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [5.5, 64.0, 0.5]}],
            blocks={(3, 64, 0): "oak_door", (3, 65, 0): "oak_door"},
        )
        world.queue(
            "move_to",
            ApiError("path_not_found", "No path to the goal!"),
            ApiError("path_not_found", "No path to the goal!"),
            _arrive,
        )
        ex, state = world.session()

        with patch.object(t2_workstations, "_merchant_stances", return_value=[(4.5, 64.0, 1.5)]):
            records = drive(TradeVillager(radius=8), ex, state)

        moves = [row["pos"] for row in _ops(records, "move_to")]
        self.assertEqual(moves, [[4.5, 64.0, 0.5], [4.5, 64.0, 0.5], [4.5, 64.0, 1.5]])
        self.assertEqual(len([call for method, call in world.calls if method == "interact"]), 1)
        self.assertEqual(state.count("bread"), 6)
        world.assert_exhausted()

    def test_lava_on_route_still_gives_up_without_edits(self):
        world = _world(
            entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [5.5, 64.0, 0.5]}],
            blocks={(3, 64, -1): "lava", (3, 64, 0): "lava", (3, 64, 1): "lava"},
        )
        world.queue("move_to", ApiError("path_not_found", "No path to the goal!"))
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(TradeVillager(radius=8), ex, state)

        self.assertEqual(len([1 for method, _ in world.calls if method == "move_to"]), 1)
        self.assertFalse([call for method, call in world.calls if method in ("dig", "interact")])
        world.assert_exhausted()

    def test_daytime_waits_by_the_villager_workstation(self):
        world = _world(
            entities=[{"id": 101, "name": "villager", "type": "villager", "pos": [6.5, 64.0, 0.5]}],
            blocks={
                (5, 64, 0): "stone", (5, 65, 0): "stone",
                (7, 64, 0): "stone", (7, 65, 0): "stone",
                (6, 64, 1): "stone", (6, 65, 1): "stone",
                (6, 64, -1): "stone", (6, 65, -1): "stone",
                (4, 64, 0): "lectern",
            },
        )
        world.st["is_day"] = True
        calls = {"visible": 0}

        def visible(*_args, **_kwargs):
            calls["visible"] += 1
            return calls["visible"] > 1

        ex, state = world.session()
        with (
            patch.object(t2_workstations, "_merchant_visible", side_effect=visible),
            patch.object(t2_workstations.time, "sleep"),
        ):
            records = drive(TradeVillager(radius=8), ex, state)

        moves = [row["pos"] for row in _ops(records, "move_to")]
        self.assertEqual(moves, [[3.5, 64.0, 0.5]])
        self.assertEqual(state.count("bread"), 6)


if __name__ == "__main__":
    unittest.main()
