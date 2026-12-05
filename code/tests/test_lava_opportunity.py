"""C-1529: diamond-layer lava bucket, in-place obsidian and resumable expeditions."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop import GOAL_MAP
from mcagent.loop.objective_opportunities import local_opportunity_reason
from mcagent.loop.post_diamond import known_lava
from mcagent.skills import lava_expedition
from mcagent.skills.diamond_camp import camp_tunnel_round
from mcagent.skills.iron_lava import FillLavaBucket
from mcagent.skills.lava_expedition import _leads, try_opportunistic_route
from mcagent.skills.lava_opportunity import (
    diamond_layer_lava_opportunity, ensure_opportunity_bucket, opportunistic_lava_blocker,
    run_opportunistic_lava,
)
from mcagent.skills.sightline import block_cell
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_iron_lava import ExpeditionWorld

_SOURCE = (20, -10, 0)


def _observe_lava(state, cell, *, level=0):
    memo_for(state).observe_lava(
        cell, {"name": "lava", "properties": {"level": level}}, dimension="overworld", fresh=True,
    )


class FlowingWorld(ExpeditionWorld):
    """A lava cell with level 2 is a flow lead, never a bucket source."""

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] in ("lava", "water"):
            block["properties"] = {"level": 2}
        return block


class CastWorld(GridWorld):
    """A checked room: one reachable source, one source under the floor, one spare water."""

    def __init__(self, *, fill=(1, -10, 0), cast=(1, -11, 1), water=(2, -10, 1), items=None):
        super().__init__(pos=(0.5, -10.0, 0.5),
                         items={"bucket": 1, "water_bucket": 1, "diamond_pickaxe": 1, "cobblestone": 8,
                                **(items or {})})
        self.st.update(dimension="overworld", is_day=True, time_of_day=6000, on_ground=True)
        self.fill_source, self.cast_source, self.water_cell = fill, cast, water
        self.held = None
        self.blocks = {}
        for x in range(-2, 5):
            for z in range(-2, 5):
                for y in (-10, -9):
                    self.blocks[(x, y, z)] = "air"
                self.blocks[(x, -11, z)] = "stone"
        if fill is not None:
            self.blocks[fill] = "lava"
        self.blocks[cast] = "lava"

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv["items"]:
            if row["name"] == "diamond_pickaxe":
                row["durability"] = [100, 100]
        inv["held"] = next((row for row in inv["items"] if row["name"] == self.held), None)
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        receipt = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return receipt

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        receipt = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        self.blocks[cell] = "air"
        return receipt

    def get_block(self, pos):
        cell = tuple(pos)
        name = self.blocks.get(cell, "stone")
        return {"name": name, "properties": {"level": 0} if name in ("lava", "water") else {}}

    def advancements(self, **_):
        return {"advancements": []}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        cell = tuple(pos)
        self.calls.append(("interact", {"pos": pos, "item": item}))
        if item == "bucket" and self.fill_source is not None and cell == self.fill_source \
                and self.blocks.get(cell) == "lava":
            self.items.update(bucket=self.items.get("bucket", 0) - 1, lava_bucket=1)
            self.blocks[cell] = "air"
            return {"changed": True, "target": list(pos)}
        if item == "water_bucket" and cell == self.water_cell:
            self.items.update(bucket=self.items.get("bucket", 0) + 1, water_bucket=0)
            self.blocks[self.cast_source] = "obsidian"
            self.blocks[self.water_cell] = "water"
            return {"changed": True, "target": list(pos)}
        if item == "bucket" and cell == self.water_cell and self.blocks.get(cell) == "water":
            self.items.update(bucket=self.items.get("bucket", 0) - 1, water_bucket=1)
            self.blocks[cell] = "air"
            return {"changed": True, "target": list(pos)}
        raise AssertionError(f"unexpected interact {item} at {cell}")


class EmptyBucketWorld(GridWorld):
    def __init__(self, *, contained=False):
        super().__init__(pos=(0.5, -10.0, 0.5), items={"water_bucket": 1})
        self.blocks = {(x, -11, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        self.pocket = (1, -11, 0)
        if contained:
            self.blocks[self.pocket] = "air"
            self.blocks[(1, -12, 0)] = "stone"
        self.poured = []

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        assert item == "water_bucket", item
        self.poured.append(tuple(pos))
        self.items.update(bucket=1, water_bucket=0)
        return {"changed": True, "target": list(pos)}


class LavaOpportunityTests(unittest.TestCase):
    def test_spare_water_bucket_uses_the_contained_pocket_not_the_open_floor(self):
        world = EmptyBucketWorld(contained=True)
        ex, state = world.session()

        drive(ensure_opportunity_bucket(ex, state), ex, state)

        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 0))
        self.assertEqual(world.poured, [world.pocket])

    def test_spare_water_bucket_never_floods_unregistered_mine_treads(self):
        world = EmptyBucketWorld()
        # A one-wide passage with a dry floor but no basin. No active sealed
        # shelter is registered, so the shelter-only guard cannot protect it.
        for x in range(-2, 3):
            for y in (-10, -9):
                for z in (-2, -1, 1, 2):
                    world.blocks[(x, y, z)] = "deepslate"
        ex, state = world.session()
        _observe_lava(state, (4, -10, 0))

        drive(run_opportunistic_lava(ex, state), ex)

        self.assertEqual(world.poured, [])
        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (0, 1))

    def test_sealed_mine_keeps_the_water_bucket_instead_of_flooding_its_retreat(self):
        world = EmptyBucketWorld()
        ex, state = world.session()
        cell = block_cell(state.st["pos"])
        state.set_sealed_shelter({"kind": "mine", "pos": cell, "scope": state.world_scope(),
                                  "mine_cells": {cell: None}})

        self.assertIn("淹没唯一退路", opportunistic_lava_blocker(state, state.st))
        drive(ensure_opportunity_bucket(ex, state), ex, state)
        self.assertEqual(world.poured, [])
        self.assertEqual(state.count("water_bucket"), 1)

    def test_diamond_layer_source_with_bucket_dispatches_tunnel_fill(self):
        world = ExpeditionWorld((0, -10, 0), _SOURCE, bucket=1, iron_pickaxe=1)
        # A dry open branch two cells before the source: the trip should stop with one gap.
        world.blocks[(_SOURCE[0] - 2, -10, 0)] = "air"
        world.blocks[(_SOURCE[0] - 2, -9, 0)] = "air"
        ex, state = world.session()
        _observe_lava(state, _SOURCE)

        self.assertEqual(opportunistic_lava_blocker(state, state.st), "")
        self.assertEqual(FillLavaBucket.blocked(state, underground=True), "")
        self.assertEqual(diamond_layer_lava_opportunity(state, state.st)[1], _SOURCE)
        self.assertNotEqual(diamond_layer_lava_opportunity(state, state.st), None)

        drive(run_opportunistic_lava(ex, state), ex, max_steps=400)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertIn("dig", ex.acts)
        self.assertIn(("interact", {"pos": list(_SOURCE), "item": "bucket"}), world.calls)
        stance = block_cell(world.st["pos"])
        self.assertNotEqual(stance[::2], _SOURCE[::2])  # Never stand inside the lava column.
        self.assertLessEqual(abs(stance[0] - _SOURCE[0]) + abs(stance[2] - _SOURCE[2]), 2)
        self.assertEqual(world.get_block((stance[0], stance[1] - 1, stance[2]))["name"], "stone")

    def test_ledger_only_source_unblocks_dispatch_and_post_diamond_planning(self):
        world = ExpeditionWorld((0, -10, 0), _SOURCE, bucket=1, iron_pickaxe=1)
        _, state = world.session()
        _observe_lava(state, _SOURCE)
        memo = memo_for(state)

        self.assertEqual(local_opportunity_reason(GOAL_MAP["lava_bucket"], state, state.st, memo), "")
        self.assertTrue(known_lava(memo))

    def test_idle_diamond_camp_round_uses_the_nearby_source(self):
        world = ExpeditionWorld((0, -10, 0), _SOURCE, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        _observe_lava(state, _SOURCE)
        camp = {"pos": [0, -10, 0], "tunnel": [[0, -10, 0]], "heading": [1, 0]}

        drive(camp_tunnel_round(ex, state, state.st, camp), ex, state, max_steps=400)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertIn("dig", ex.acts)  # The idle camp round cut the enclosing tunnel.

    def test_flowing_lava_cell_is_not_an_opportunity(self):
        world = FlowingWorld((0, -10, 0), _SOURCE, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        _observe_lava(state, _SOURCE, level=2)

        self.assertIn("没有已确认静止岩浆源", opportunistic_lava_blocker(state, state.st))
        self.assertIsNone(diamond_layer_lava_opportunity(state, state.st))
        drive(run_opportunistic_lava(ex, state), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("lava_bucket"), 0)

    def test_spare_water_bucket_casts_obsidian_after_fill(self):
        world = CastWorld()
        ex, state = world.session()
        remember_underground(state)
        _observe_lava(state, world.fill_source)
        _observe_lava(state, world.cast_source)

        drive(run_opportunistic_lava(ex, state), ex)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)  # Poured and recovered.
        pours = [call for call in world.calls if call[0] == "interact"
                 and call[1]["item"] == "water_bucket"]
        self.assertEqual([tuple(call[1]["pos"]) for call in pours], [world.water_cell])

    def test_full_bucket_still_casts_on_a_neighbouring_remembered_source(self):
        world = CastWorld(fill=None, items={"lava_bucket": 1})
        ex, state = world.session()
        remember_underground(state)
        _observe_lava(state, world.cast_source)

        drive(run_opportunistic_lava(ex, state), ex, state)

        self.assertEqual((state.count("lava_bucket"), state.count("obsidian"), state.count("water_bucket")),
                         (1, 1, 1))
        self.assertEqual([call[1]["item"] for call in world.calls if call[0] == "interact"],
                         ["water_bucket", "bucket"])

    def test_remote_expedition_budget_scales_with_distance(self):
        source = (30, -10, 0)
        world = ExpeditionWorld((0, -10, 0), source, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        _observe_lava(state, source)  # Ledger-only: no lava_source resource entry.

        with patch.object(lava_expedition, "_MAX_SECONDS", 0.01):
            drive(FillLavaBucket(), ex, state, max_steps=800)

        self.assertEqual(state.count("lava_bucket"), 1)

    def test_opportunistic_route_pause_keeps_the_same_source_for_the_retry(self):
        source = (30, -10, 0)
        world = ExpeditionWorld((0, -10, 0), source, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        _observe_lava(state, source)

        with (patch.object(lava_expedition, "_MAX_SECONDS", 0.0),
              patch.object(lava_expedition, "_BUDGET_STEP_S", 0.0)):
            drive(try_opportunistic_route(ex, state, source), ex, state)

        self.assertEqual(lava_expedition._RESUME.get(state), source)
        drive(FillLavaBucket(), ex, state, max_steps=800)
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertNotIn(state, lava_expedition._RESUME)

    def test_resume_target_outranks_a_nearer_source(self):
        world = ExpeditionWorld((0, -10, 0), (8, -10, 0), bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        near, far = (4, -10, 0), (8, -10, 0)
        for cell in (near, far):
            memo_for(state).record_seen("lava_source", "lava", cell)
        lava_expedition._RESUME[state] = far
        try:
            leads, _saved = _leads(state, state.st, (), bucket=True)
        finally:
            lava_expedition._RESUME.pop(state, None)

        self.assertEqual(leads[0], far)


if __name__ == "__main__":
    unittest.main()
