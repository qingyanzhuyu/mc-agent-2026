"""Regression coverage for retargeting on descent and iron drops behind a wall."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills.iron import IRON_ORES, SmeltIron, _OreDropUncollected, _OreExclusions
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.world_memo import memo_for, reset_all_world_memos

from test_c1523_memo_iron import MemoIronWorld, dig_cells
from test_iron import IronBranchWorld, ProspectingWorld


class WallDropWorld(IronBranchWorld):
    ore = (0, 28, 1)
    drop = [4.5, 28.0, 0.5]
    wall = ((1, 28, 0), (1, 29, 0))

    def __init__(self, hazard=None):
        blocks = {(x, y, z): "stone" for x in range(-1, 6) for y in range(26, 32)
                  for z in range(-1, 2)}
        for x in (0, 2, 3, 4):
            for y in (28, 29):
                blocks.pop((x, y, 0))
        if hazard == "water":
            blocks[(1, 28, -1)] = "water"
        elif hazard == "pit":
            blocks.pop((2, 27, 0))
        super().__init__(y=28, ore=self.ore, blocks=blocks)
        self.no_drop = True
        self.pending = False

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        receipt = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if tuple(pos) == self.ore:
            self.pending = True
        return receipt

    def get_entities(self, *, radius, types):
        return {"entities": [{"id": 42, "name": "item", "type": "other",
                              "pos": self.drop, "item": "raw_ironx1"}] if self.pending else []}

    def move_to(self, *args, pos=None, **kwargs):
        if pos == self.drop and any(cell in self.blocks for cell in self.wall):
            self.calls.append(("blocked_drop_move", {"pos": pos}))
            raise ApiError("path_not_found", "wall blocks drop")
        result = super().move_to(*args, pos=pos, **kwargs)
        if pos == self.drop and self.pending:
            self.pending = False
            self.items["raw_iron"] = 1
        return result


class IronHotfixTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()
        self.addCleanup(reset_all_voxel_caches)
        self.addCleanup(reset_all_world_memos)
        zones = patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])
        zones.start()
        self.addCleanup(zones.stop)

    def test_stair_retargets_to_same_level_memo_instead_of_closer_lower_guide(self):
        ore, old_guide = (2, 39, -10), (3, 36, 0)
        blocks = {(x, y, z): "stone" for x in range(-2, 12) for y in range(34, 46)
                  for z in range(-13, 4)}
        blocks.pop((0, 42, 0))
        blocks.pop((0, 43, 0))
        blocks.pop((2, 40, -10))
        world = IronBranchWorld(y=42, ore=ore, exposed_by=(2, 40, -9), blocks=blocks)
        ex, state = world.session()
        memo = memo_for(state)
        for cell in (ore, old_guide):
            memo.record_seen("iron_ore", "iron_ore", cell, dimension="overworld")
        found = []
        skill, excluded = SmeltIron(count=1), _OreExclusions()

        def flow():
            found.extend((yield from skill._prospect(
                ex, state, excluded, in_reach_only=True, checked_wide_shallow=True,
            )))
            yield from skill._mine(ex, state, found[0], IRON_ORES, "raw_iron", excluded=excluded)

        drive(flow(), ex, max_steps=180)
        self.assertEqual(found, [list(ore)])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(state.pos[1], 40)

    def test_reused_shaft_uses_confirmed_underground_arrival(self):
        world = MemoIronWorld(y=40, ore=(10, 40, 0), expose_from=(9, 40, 0))
        world.st["pos"] = [0.5, 96.0, 0.5]
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp((0, 96, 0), mine_entry=(4, 96, 0))
        memo.record_seen("iron_ore", "iron_ore", world.ore, dimension="overworld")
        found = []

        def arrive(ex, state, **kwargs):
            yield from ()
            world.st["pos"] = [0.5, 40.0, 0.5]

        def flow():
            found.extend((yield from SmeltIron(count=1)._prospect(
                ex, state, _OreExclusions(), in_reach_only=True, checked_wide_shallow=True,
            )))

        with patch("mcagent.skills.iron.navigate_to_shaft", new=arrive):
            drive(flow(), ex, max_steps=120)
        self.assertEqual(found, [list(world.ore)])
        self.assertEqual(state.pos[1], 40)
        self.assertTrue(all(y in (40, 41) for _, y, _ in dig_cells(world)))

    def test_normal_scan_routes_hidden_same_level_memo_to_tunnel(self):
        world = MemoIronWorld(y=40, ore=(10, 40, 0), expose_from=(9, 40, 0))
        ex, state = world.session()
        memo_for(state).record_seen("iron_ore", "iron_ore", world.ore, dimension="overworld")
        targets = {}
        candidates = SmeltIron()._ore_candidates(ex, state, radius=16, tunnel_targets=targets)
        self.assertEqual(targets, {world.ore: "iron_ore"})
        self.assertNotIn(list(world.ore), candidates)

    def test_normal_scan_keeps_closer_exposed_ore_ahead_of_hidden_memo(self):
        world = MemoIronWorld(y=40, ore=(10, 40, 0), expose_from=(9, 40, 0))
        exposed = (1, 40, 0)
        world.blocks[exposed] = "iron_ore"
        ex, state = world.session()
        memo_for(state).record_seen("iron_ore", "iron_ore", world.ore, dimension="overworld")
        targets = {}
        candidates = SmeltIron()._ore_candidates(ex, state, radius=16, tunnel_targets=targets)
        self.assertEqual(candidates[0], list(exposed))
        self.assertNotIn(world.ore, targets)

    def test_recovers_four_block_drop_after_cutting_two_wall_blocks(self):
        world = WallDropWorld()
        ex, state = world.session()
        drive(SmeltIron(count=1)._mine(ex, state, list(world.ore), IRON_ORES, "raw_iron"), ex)
        self.assertEqual(dig_cells(world), [world.ore, *reversed(world.wall)])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertTrue(any(op == "blocked_drop_move" for op, _ in world.calls))

    def test_recovers_lower_drop_only_along_supported_stairs(self):
        for missing_tread in (False, True):
            with self.subTest(missing_tread=missing_tread):
                world = WallDropWorld()
                world.drop = [4.5, 24.0, 0.5]
                for x, y in enumerate(range(27, 23, -1), 1):
                    world.blocks[x, y - 1, 0] = "stone"
                    world.blocks.pop((x, y, 0), None)
                    if x > 1:
                        world.blocks.pop((x, y + 1, 0), None)
                        world.blocks.pop((x, y + 2, 0), None)
                if missing_tread:
                    world.blocks.pop((2, 25, 0))
                ex, state = world.session()
                flow = SmeltIron(count=1)._mine(ex, state, list(world.ore), IRON_ORES, "raw_iron")
                if missing_tread:
                    with self.assertRaises(_OreDropUncollected):
                        drive(flow, ex)
                    self.assertEqual(dig_cells(world), [world.ore])
                else:
                    drive(flow, ex)
                    self.assertEqual(state.count("raw_iron"), 1)
                    self.assertEqual([a["pos"][1] for op, a in world.calls if op == "move_to"], [27, 26, 25, 24])

    def test_drop_recovery_does_not_open_wall_to_liquid_or_missing_floor(self):
        for hazard in ("water", "pit"):
            with self.subTest(hazard=hazard):
                world = WallDropWorld(hazard)
                ex, state = world.session()
                with self.assertRaises(_OreDropUncollected):
                    drive(SmeltIron(count=1)._mine(ex, state, list(world.ore), IRON_ORES, "raw_iron"), ex)
                self.assertEqual(dig_cells(world), [world.ore])
                self.assertEqual(state.pos, [0.5, 28.0, 0.5])

    def test_ordinary_refill_preserves_supported_neighbor_after_two_losses(self):
        first, second = (2, 65, 0), (2, 65, 1)
        supported, unsupported = (3, 65, 1), (3, 65, 0)
        world = ProspectingWorld(
            items={"iron_pickaxe": 1},
            blocks=dict.fromkeys((first, second, supported, unsupported), "iron_ore")
            | {(3, 64, 1): "stone"},
            exposed_after={supported: second, unsupported: second},
        )
        dig = world.dig

        def dig_with_losses(pos, **kwargs):
            world.no_drop = tuple(pos) != supported
            return dig(pos, **kwargs)

        world.dig = dig_with_losses
        ex, state = world.session()
        drive(SmeltIron(count=1, async_lease=False)._collect(ex, state), ex)
        self.assertEqual(dig_cells(world), [first, second, supported])
        self.assertEqual(world.blocks[unsupported], "iron_ore")
        self.assertEqual(state.count("raw_iron"), 1)
