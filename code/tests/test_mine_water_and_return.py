"""Offline regressions for dry mining, plateau prospecting, and stair returns."""
from __future__ import annotations

import time
import unittest
from contextlib import closing
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.mine_return import record_mine_trail, return_to_surface_from_mine
from mcagent.skills.mining import MineStepUnsafe, mine_step, safe_mine_column
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class _PlateauWorld(GridWorld):
    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        return {"blocks": []}


class _StairWorld(GridWorld):
    def move_to(self, *args, pos, rng=1, **kwargs):
        cx, cy, cz = block_cell(self.st["pos"])
        x, y, z = block_cell(pos)
        clearance = ((cx, cy + 2, cz), (x, y, z), (x, y + 1, z))
        if (rng >= 1 or y != cy + 1 or abs(x - cx) + abs(z - cz) != 1
                or any(self.get_block(c)["name"] != "air" for c in clearance)
                or self.get_block((x, y - 1, z))["name"] != "stone"):
            raise ApiError("stalled", "no path to waypoint")
        if x < 0:
            # A false success must not be treated as an actual climb.
            return {"pos": pos}
        return super().move_to(*args, pos=pos, rng=rng, **kwargs)


class MineWaterAndReturnTests(unittest.TestCase):
    def test_fluid_in_column_or_adjacent_faces_prevents_descent(self):
        for cell, name, props in (
            ((2, 63, 0), "minecraft:water", {}),
            ((1, 64, 1), "minecraft:lava", {}),
            ((1, 65, -1), "flowing_water", {}),
            ((0, 63, 0), "oak_stairs", {"waterlogged": True}),
            ((1, 64, -1), "oak_stairs", {"waterlogged": "true"}),
            ((2, 65, 0), "bubble_column", {}),
            ((1, 62, 0), "stone", {"waterlogged": True}),  # support
            ((1, 66, 0), "stone", {"waterlogged": True}),  # roof
            ((1, 64, 0), "stone", {"waterlogged": True}),  # cut
        ):
            for batched in (False, True):
                with self.subTest(cell=cell, name=name, batched=batched):
                    world = GridWorld(
                        blocks={(0, 63, 0): "stone", **{(1, y, 0): "stone" for y in range(62, 67)}},
                        items={"stone_pickaxe": 1},
                    )
                    get_block = world.get_block
                    world.get_block = lambda pos: ({"name": name, "properties": props}
                                                   if tuple(pos) == cell else get_block(pos))
                    if batched:
                        world.get_blocks_batch = lambda cells, **kw: {c: world.get_block(c) for c in cells}
                    ex, state = world.session()
                    self.assertFalse(safe_mine_column(ex, [1, 63, 0]))
                    with self.assertRaises(MineStepUnsafe):
                        drive(mine_step(ex, state, [1, 63, 0]), ex)
                    self.assertNotIn("dig", ex.acts)

    def test_prospect_on_y105_plateau_cuts_without_a_lower_site(self):
        world = _PlateauWorld(
            pos=(0.5, 105, 0.5), items={"stone_pickaxe": 1},
            blocks={(0, 104, 0): "stone", **{(1, y, 0): "stone" for y in range(103, 106)}},
        )
        ex, state = world.session()
        with closing(SmeltIron(count=1)._prospect(ex, state, _OreExclusions(), in_reach_only=False)) as prospect:
            def first_cut():
                for step in prospect:
                    yield step
                    if step["op"] == "dig":
                        return
                self.fail("prospect stopped without cutting a staircase on the plateau")

            steps = drive(first_cut(), ex)
        self.assertEqual(steps[-1]["pos"], [1, 105, 0])
        self.assertNotIn("move_to", ex.acts)

    def test_stalled_return_skips_wet_cut_and_continues_under_high_ceiling(self):
        world = _StairWorld(pos=(0.5, 62, 0.5), blocks={
            (0, 64, 0): "dirt",  # Jump headroom at the start.
            (1, 62, 0): "stone", (1, 63, 0): "dirt",  # Wet candidate.
            (2, 63, 0): "water",
            (-1, 62, 0): "stone",  # Dry but stalls.
            (0, 62, 1): "stone", (0, 63, 2): "stone",  # Dry way out.
            (0, 73, 1): "stone",  # Ten above the first landing: not surface yet.
        })
        ex, state = world.session()
        memo_for(state).set_mine_shaft([0, 66, 0], dimension="overworld")
        record_mine_trail(state, [(0.5, 66.0, 0.5), (-0.5, 63.0, 0.5), (0.5, 62.0, 0.5)],
                          scope=state.world_scope())
        result = []

        def climb():
            result.append((yield from return_to_surface_from_mine(ex, state, target_y=65)))

        steps = drive(climb(), ex)
        self.assertEqual(result, [True])
        self.assertEqual(world.st["pos"], [0.5, 64.0, 2.5])
        self.assertIn("stalled", [step.get("error_code") for step in steps])
        self.assertEqual([s["pos"] for s in steps if s.get("reason") == "mine_return_climb" and s["op"] == "move_to"],
                         [[-0.5, 63.0, 0.5], [0.5, 63.0, 1.5], [0.5, 64.0, 2.5]])
        self.assertNotIn((0, 64, 0), world.blocks)
        self.assertEqual(world.blocks[(1, 63, 0)], "dirt")

    def test_climb_does_not_cut_toward_a_waterlogged_neighbor(self):
        world = _StairWorld(pos=(0.5, 50, 0.5), blocks={
            (0, 52, 0): "dirt",
            (1, 50, 0): "stone", (1, 51, 0): "dirt",
        })
        get_block = world.get_block
        world.get_block = lambda pos: ({"name": "oak_stairs", "properties": {"waterlogged": "true"}}
                                       if tuple(pos) == (2, 51, 0) else get_block(pos))
        ex, state = world.session()
        result = []

        def climb():
            result.append((yield from return_to_surface_from_mine(ex, state, target_y=54)))

        drive(climb(), ex)
        self.assertEqual(result, [False])
        self.assertNotIn("dig", ex.acts)


class _CaveProspectWorld(GridWorld):
    def __init__(self, blocks, *, exposed_after=None):
        super().__init__(blocks={(0, 63, 0): "stone", **blocks},
                         items={"stone_pickaxe": 1, "cobblestone": 8})
        self.st["dimension"] = "overworld"
        self.exposed_after = exposed_after or {}

    def get_blocks_batch(self, positions, **kwargs):
        return {tuple(pos): self.get_block(pos) for pos in positions}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is not None:
            self._need(tool)
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "iron_ore" and (collect or tool is not None):
            if collect:
                self.items["iron_ore"] -= 1
            self.items["raw_iron"] = self.items.get("raw_iron", 0) + 1
            if tool is not None:
                result.update(tool=tool, gained={"raw_iron": 1})
        return result

    def find_blocks(self, types=None, radius=16, limit=20):
        return {"blocks": [{"name": self.blocks[ore], "pos": list(ore)}
                           for ore, cover in self.exposed_after.items()
                           if cover not in self.blocks and self.blocks.get(ore) in (types or ())]}


class IronCaveBreachTests(unittest.TestCase):
    @staticmethod
    def east_cave():
        return {
            # East: the cave opens at body height, not at the planned landing.
            (1, 62, 0): "stone", (1, 64, 0): "stone", (2, 64, 0): "cave_air",
            # South is wet; north does not have a supporting block.
            (0, 62, 1): "stone", (0, 63, 1): "water", (0, 64, -1): "stone",
        }

    @staticmethod
    def prospect(ex, state):
        return drive(SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)

    def assert_locally_blocked(self, ex, state):
        with self.assertRaises(EnvBlocked) as caught:
            self.prospect(ex, state)
        self.assertEqual(caught.exception.missing_predicate, "exposed_iron")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")

    @staticmethod
    def action_cells(world, action):
        return [tuple(args["pos"]) for op, args in world.calls if op == action]

    def test_redispatch_uses_other_dry_edge_without_reopening_plug(self):
        west = (-1, 63, 0)
        ore = (-2, 63, 0)
        world = _CaveProspectWorld({**self.east_cave(), west: "stone", ore: "iron_ore"},
                                  exposed_after={ore: west})
        ex, state = world.session()
        self.assert_locally_blocked(ex, state)
        self.assertEqual(self.action_cells(world, "dig"), [(1, 64, 0)])
        self.assertEqual(self.action_cells(world, "place"), [(1, 64, 0)])
        self.assertEqual(self.action_cells(world, "move_to"), [])

        world.blocks[(-1, 62, 0)] = "stone"
        world.invalidate_block_cache((-1, 62, 0))
        steps = self.prospect(ex, state)
        self.assertEqual(self.action_cells(world, "dig"), [(1, 64, 0), west, ore])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(self.action_cells(world, "place"), [(1, 64, 0)])
        self.assertEqual(self.action_cells(world, "move_to"), [(-0.5, 63.0, 0.5)])
        self.assertFalse(any(step.get("reason") == "plug_cave_breach" for step in steps))

    def test_multiple_seals_at_same_origin_survive_redispatch(self):
        world = _CaveProspectWorld({**self.east_cave(), (-1, 62, 0): "stone",
                                   (-1, 64, 0): "stone", (-2, 64, 0): "cave_air"})
        ex, state = world.session()
        for _ in range(2):
            self.assert_locally_blocked(ex, state)
        plugs = [(1, 64, 0), (-1, 64, 0)]
        self.assertEqual(self.action_cells(world, "dig"), plugs)
        self.assertEqual(self.action_cells(world, "place"), plugs)
        self.assertEqual(self.action_cells(world, "move_to"), [])

    def test_iron_collected_during_breach_can_be_smelted_without_relocation(self):
        world = _CaveProspectWorld({**self.east_cave(), (1, 64, 0): "iron_ore"})
        ex, state = world.session()
        self.prospect(ex, state)
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(self.action_cells(world, "place"), [(1, 64, 0)])
        self.assertEqual(self.action_cells(world, "move_to"), [])

    def test_backtracks_from_sealed_dead_end_without_exhausting_chunk(self):
        breach = (2, 63, 0)
        world = _CaveProspectWorld({(1, 62, 0): "stone", (2, 61, 0): "stone",
                                   breach: "stone", (3, 63, 0): "cave_air"})
        ex, state = world.session()
        for _ in range(2):
            self.assert_locally_blocked(ex, state)
        self.assertEqual(self.action_cells(world, "dig"), [breach])
        self.assertEqual(self.action_cells(world, "place"), [breach])
        self.assertEqual(self.action_cells(world, "move_to"),
                         [(1.5, 63.0, 0.5), (0.5, 64.0, 0.5)] * 2)

    def test_removed_plug_does_not_block_the_landing_until_expiry(self):
        world = _CaveProspectWorld(self.east_cave())
        ex, state = world.session()
        self.assert_locally_blocked(ex, state)
        world.blocks.pop((1, 64, 0))  # No local action or cache invalidation.
        with self.assertRaises(EnvBlocked) as caught:
            self.prospect(ex, state)
        self.assertEqual(caught.exception.missing_predicate, "dry_iron_shaft")
        self.assertIn((1.5, 63.0, 0.5), self.action_cells(world, "move_to"))
        self.assertEqual(self.action_cells(world, "place"), [(1, 64, 0)])

    def test_exclusion_expires_and_does_not_cross_world_scope(self):
        for invalidation in ("expiry", "dimension_round_trip"):
            with self.subTest(invalidation=invalidation), patch("mcagent.skills.iron.time", wraps=time) as clock:
                clock.monotonic.return_value = 1.0
                world = _CaveProspectWorld(self.east_cave())
                ex, state = world.session()
                self.assert_locally_blocked(ex, state)
                clock.monotonic.return_value = 120.0
                self.assert_locally_blocked(ex, state)
                self.assertEqual(self.action_cells(world, "place"), [(1, 64, 0)])
                if invalidation == "expiry":
                    clock.monotonic.return_value = 121.0
                else:
                    for dimension in ("the_nether", "overworld"):
                        world.st["dimension"] = dimension
                        state.refresh_status(ex.client, max_age_s=0)
                self.assert_locally_blocked(ex, state)
                self.assertEqual(self.action_cells(world, "place"), [(1, 64, 0)] * 2)
