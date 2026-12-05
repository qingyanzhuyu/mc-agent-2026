"""C-1574: a wet recorded retreat must be cleared, not retried forever as a pure refusal."""
from __future__ import annotations

import unittest

from mcagent.runtime import Replan
from mcagent.skills import base as skill_base
from mcagent.skills.mine_shelter import open_mine_shelter
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos


class WetRetreatWorld(GridWorld):
    """A sealed mine whose only retreat tread holds a poured water source.

    Layout along x: deep stance (-3) <- wet tread (-2) <- sealed root (0) -> plugged exit (1).
    """

    def __init__(self, *, y=12, items=None):
        blocks = {(x, dy, z): "stone" for x in range(-5, 6) for dy in (y - 1, y, y + 1) for z in (-1, 0, 1)}
        for x in (-3, -2, -1, 0):
            blocks[(x, y, 0)] = "air"
            blocks[(x, y + 1, 0)] = "air"
        blocks[(1, y, 0)] = "cobblestone"
        blocks[(1, y + 1, 0)] = "cobblestone"
        super().__init__(pos=(-2.5, float(y), 0.5), blocks=blocks,
                         items={"stone_pickaxe": 1, "cobblestone": 8, **(items or {})})
        self.y = y
        self.root = (0, y, 0)
        self.stance = (-3, y, 0)
        self.water = (-2, y, 0)
        self.plugs = ((1, y, 0), (1, y + 1, 0))
        self.blocks[self.water] = "water"
        self.blocks[self.stance] = "water"  # The pour also flooded the stance (ep-001071).
        self.interacts: list[tuple[str, tuple[int, int, int]]] = []
        self.st.update(dimension="overworld", is_day=True, time_of_day=6000, on_ground=True, in_water=True)

    def get_block(self, pos):
        cell = tuple(int(v) for v in pos)
        name = self.blocks.get(cell, "stone")
        level = 0 if cell == self.water else 1
        return {"name": name, "pos": list(cell),
                "properties": {"level": level} if name == "water" else {}}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(int(v) for v in pos)
        result = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        self.blocks[cell] = "air"  # A sparse table's default is stone; a cut cell really turns to air.
        return result

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        cell = tuple(int(v) for v in pos)
        self.interacts.append((item, cell))
        if item == "bucket" and cell == self.water and self.blocks.get(cell) == "water":
            self.items.update(bucket=self.items.get("bucket", 0) - 1, water_bucket=1)
            self.blocks[cell] = "air"
            self.invalidate_block_cache(cell)
            return {"changed": True, "target": list(pos)}
        raise AssertionError(f"unexpected interact {item} at {cell}")


class WetRetreatTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        skill_base._COOLDOWN.clear()
        self.addCleanup(reset_all_world_memos)

    def _info(self, state):
        info = {
            "kind": "mine", "scope": state.world_scope(), "dim": "overworld",
            "pos": self.world.root, "cap": (0, self.world.y + 2, 0),
            "mine_cells": {(-3, self.world.y, 0): (-2, self.world.y, 0),
                           (-2, self.world.y, 0): (-1, self.world.y, 0),
                           (-1, self.world.y, 0): self.world.root,
                           self.world.root: None},
            "work_air": ((0, self.world.y, 0), (0, self.world.y + 1, 0)),
            "exit_cells": ((1, self.world.y, 0),),
            "exit_pick_uses": len(self.world.plugs),
            "exit_plan": {"seal_cells": self.world.plugs},
            "breach_plugs": (), "heading": (1, 0), "entered_at": 0.0,
        }
        memo_for(state).record_mine_shelter_exit(info["scope"], info["pos"], self.world.plugs)
        return info

    def _open(self, **items):
        self.world = WetRetreatWorld(items=items)
        ex, state = self.world.session()
        drive(open_mine_shelter(ex, state, self._info(state)), ex)
        return ex, state

    def test_empty_bucket_scoops_the_source_and_unseals_the_exit(self):
        ex, state = self._open(bucket=1)

        self.assertEqual(self.world.interacts, [("bucket", self.world.water)])
        self.assertEqual(self.world.blocks.get(self.world.water), "air")
        self.assertEqual(state.count("bucket"), 0)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(block_cell(self.world.st["pos"]), self.world.root)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(self.world.blocks.get(self.world.plugs[0]), "air")
        self.assertEqual(self.world.blocks.get(self.world.plugs[1]), "air")

    def test_without_a_bucket_the_source_is_replaced_by_a_block_and_cut_again(self):
        ex, state = self._open()

        self.assertEqual(self.world.interacts, [])
        self.assertEqual(self.world.blocks.get(self.world.water), "air")
        kinds = [(kind, tuple(req.get("pos") or ())) for kind, req in self.world.calls
                 if kind in ("place", "dig")]
        self.assertEqual(kinds[0], ("place", self.world.water))
        self.assertEqual(kinds[1], ("dig", self.world.water))
        self.assertEqual(block_cell(self.world.st["pos"]), self.world.root)
        self.assertIsNone(state.get_sealed_shelter())

    def test_flow_with_its_source_out_of_reach_is_still_a_clean_refusal(self):
        world = WetRetreatWorld(items={"bucket": 1})
        self.world = world
        world.blocks[world.water] = "water"
        world.get_block = lambda pos: {
            "name": "water" if tuple(int(v) for v in pos) == world.water else "stone",
            "properties": {"level": 1},
        }
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "回封口矿道的原路不再干燥可站"):
            drive(open_mine_shelter(ex, state, self._info(state)), ex)
        self.assertEqual(world.interacts, [])
        self.assertEqual(world.blocks.get(world.water), "water")


if __name__ == "__main__":
    unittest.main()
