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
    """A sealed mine with a submerged tread that cannot use shallow wading.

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
        self.flooded = ((-2, y, 0), (-2, y + 1, 0))
        self.sources = set(self.flooded)
        self.plugs = ((1, y, 0), (1, y + 1, 0))
        self.blocks.update(dict.fromkeys(self.flooded, "water"))
        self.interacts: list[tuple[str, tuple[int, int, int]]] = []
        self.st.update(dimension="overworld", is_day=True, time_of_day=6000, on_ground=True)

    def get_block(self, pos):
        cell = tuple(int(v) for v in pos)
        name = self.blocks.get(cell, "stone")
        level = 0 if cell in self.sources else 1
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
        if item == "bucket" and cell in self.sources and self.blocks.get(cell) == "water":
            self._need(item)
            self.items["bucket"] -= 1
            self.items["water_bucket"] = self.items.get("water_bucket", 0) + 1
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

    def test_buckets_clear_the_submerged_tread_and_unseal_the_exit(self):
        ex, state = self._open(bucket=2)

        self.assertEqual(self.world.interacts, [("bucket", cell) for cell in self.world.flooded])
        self.assertTrue(all(self.world.blocks[cell] == "air" for cell in self.world.flooded))
        self.assertEqual(state.count("bucket"), 0)
        self.assertEqual(state.count("water_bucket"), 2)
        self.assertEqual(block_cell(self.world.st["pos"]), self.world.root)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(self.world.blocks.get(self.world.plugs[0]), "air")
        self.assertEqual(self.world.blocks.get(self.world.plugs[1]), "air")

    def test_without_a_bucket_the_submerged_tread_is_plugged_and_cut_again(self):
        ex, state = self._open()

        self.assertEqual(self.world.interacts, [])
        self.assertTrue(all(self.world.blocks[cell] == "air" for cell in self.world.flooded))
        kinds = [(kind, tuple(req.get("pos") or ())) for kind, req in self.world.calls
                 if kind in ("place", "dig")]
        self.assertEqual(kinds[:4], [(kind, cell) for cell in self.world.flooded for kind in ("place", "dig")])
        self.assertEqual(block_cell(self.world.st["pos"]), self.world.root)
        self.assertIsNone(state.get_sealed_shelter())

    def test_submerged_tread_without_a_reachable_source_is_a_clean_refusal(self):
        world = WetRetreatWorld(items={"bucket": 1})
        self.world = world
        world.sources.clear()
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "回封口矿道的原路不再干燥可站"):
            drive(open_mine_shelter(ex, state, self._info(state)), ex)
        self.assertEqual(world.interacts, [])
        self.assertFalse(any(kind in ("move_to", "place", "dig") for kind, _ in world.calls))
        self.assertTrue(all(world.blocks[cell] == "water" for cell in world.flooded))


if __name__ == "__main__":
    unittest.main()
