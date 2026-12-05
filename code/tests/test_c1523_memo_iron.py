"""C-1523：近场没有露铁时按台账（world_memo）里的已知铁矿开封闭短隧/指方向，而不是直接报未找到。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.iron_memo import memo_iron_targets
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.world_memo import memo_for, reset_all_world_memos

from test_iron import IronBranchWorld


class MemoIronWorld(IronBranchWorld):
    """Y=16 铁层：身边 8 格全是岩石，台账里记着 20 格外的铁矿。"""

    def __init__(self, *, y=16, ore=(20, 16, 0), expose_from=(19, 16, 0), pick_uses=131):
        blocks = {(x, by, z): "stone"
                  for x in range(-1, 23) for z in range(-2, 3) for by in (y - 1, y, y + 1, y + 2)}
        blocks[(0, y, 0)] = "air"
        blocks[(0, y + 1, 0)] = "air"
        blocks[tuple(ore)] = "iron_ore"
        super().__init__(y=y, ore=tuple(ore), exposed_by=tuple(expose_from), blocks=blocks)
        self.st["pos"] = [0.5, float(y), 0.5]
        self.pick_uses = pick_uses
        self.ore = tuple(ore)


class MemoWideWorld(GridWorld):
    """地表 Y=63、身边没有露铁，台账里记着 20 格外、18 格深的铁矿。"""

    def __init__(self, ore=(20, 45, 0)):
        super().__init__(
            pos=(0.5, 63.0, 0.5),
            blocks={(x, 62, z): "stone" for x in range(-2, 24) for z in range(-2, 3)},
            items={"stone_pickaxe": 1},
        )
        self.ore = tuple(ore)

    def find_blocks(self, types=None, radius=16, limit=20):
        self.calls.append(("find_blocks", {"types": types, "radius": radius}))
        return {"blocks": []}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv["items"]:
            if row["name"] == "stone_pickaxe":
                row["durability"] = [131, 131]
        return inv


def dig_cells(world):
    return [tuple(args["pos"]) for op, args in world.calls if op == "dig"]


class MemoIronTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()
        self.addCleanup(reset_all_voxel_caches)
        self.addCleanup(reset_all_world_memos)
        zones = patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])
        zones.start()
        self.addCleanup(zones.stop)

    def test_reach_only_memo_target_twenty_blocks_away_is_tunnelled_not_failed(self):
        world = MemoIronWorld()
        ex, state = world.session()
        memo_for(state).record_seen("iron_ore", "iron_ore", list(world.ore), dimension="overworld")
        hits: list[list[int]] = []

        def flow():
            hits.extend((yield from SmeltIron(count=1)._prospect(
                ex, state, _OreExclusions(), in_reach_only=True,
            )))

        drive(flow(), ex, max_steps=400)

        self.assertEqual(hits, [list(world.ore)])
        cuts = dig_cells(world)
        self.assertNotIn(world.ore, cuts)
        self.assertTrue(all(z == 0 and y in (16, 17) for x, y, z in cuts), cuts)
        self.assertGreaterEqual(max(x for x, _, _ in cuts), 15)
        self.assertLessEqual(max(x for x, _, _ in cuts), 19)

    def test_walk_failed_memo_target_is_still_tunnelled_when_in_short_range(self):
        world = MemoIronWorld(ore=(6, 16, 0), expose_from=(5, 16, 0))
        ex, state = world.session()
        excluded = _OreExclusions(points={world.ore}, walk_failed={world.ore})
        memo_for(state).record_seen("iron_ore", "iron_ore", list(world.ore), dimension="overworld")
        targets: dict = {}
        cands = SmeltIron()._ore_candidates(
            ex, state, in_reach_only=True, tunnel_targets=targets, excluded=excluded,
        )
        self.assertEqual(cands, [])
        self.assertEqual(targets, {world.ore: "iron_ore"})

    def test_memo_targets_are_nearest_first_and_radius_bounded(self):
        world = MemoWideWorld()
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("iron_ore", "iron_ore", [20, 45, 0], dimension="overworld")
        memo.record_seen("iron_ore", "iron_ore", [5, 45, 0], dimension="overworld")
        hits = memo_iron_targets(state, state.st, radius=20)
        self.assertEqual([cell for _, cell in hits], [(5, 45, 0)])
        ordered = memo_iron_targets(state, state.st, radius=40)
        self.assertEqual([cell for _, cell in ordered], [(5, 45, 0), (20, 45, 0)])

    def test_short_memo_target_enters_the_tunnel_targets_for_reach_only_scans(self):
        world = MemoIronWorld(ore=(6, 16, 0), expose_from=(5, 16, 0))
        ex, state = world.session()
        memo_for(state).record_seen("iron_ore", "iron_ore", list(world.ore), dimension="overworld")
        targets: dict = {}
        cands = SmeltIron()._ore_candidates(ex, state, in_reach_only=True, tunnel_targets=targets)
        self.assertEqual(cands, [])
        self.assertEqual(targets, {world.ore: "iron_ore"})


if __name__ == "__main__":
    unittest.main()
