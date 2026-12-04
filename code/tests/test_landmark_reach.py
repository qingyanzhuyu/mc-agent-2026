import unittest

from mcagent.client import ApiError
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, goto_known_landmark_or_biome, landmark_route_cooling
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nav_recovery import RecoveryGridWorld
from test_stage2_t3_biomes import BiomeWorld


class _BarrierWorld(RecoveryGridWorld):
    """Require the local repair before allowing the scripted long leg."""

    def __init__(self, blocks, anchor, edit_ready, *, items=None):
        super().__init__(blocks=blocks, items=items)
        self.anchor, self.edit_ready = anchor, edit_ready

    def move_to(self, *args, pos=None, **kwargs):
        dest = block_cell(pos)
        if dest == self.anchor:
            if not self.edit_ready(self):
                raise ApiError("path_not_found", "barrier on approach")
        else:
            x, y, z = dest
            sx, sy, sz = block_cell(self.st["pos"])
            if (abs(x - sx) + abs(z - sz) > 1 or abs(y - sy) > 1
                    or self.blocks.get((x, y - 1, z), "air") in {"air", "water"}
                    or any(self.blocks.get((x, y + dy, z), "air") != "air" for dy in (0, 1))):
                raise ApiError("path_not_found", "unsafe local step")
        return super().move_to(*args, pos=pos, **kwargs)


class LandmarkReachTests(unittest.TestCase):
    def _route(self, world, kind):
        ex, state = world.session()
        memo_for(state).record_landmark(kind, world.anchor)
        return ex, state, goto_known_landmark_or_biome(ex, state, kind, min_dist=0, rng=0)

    def test_surface_nest_route_builds_steps_up_two_block_banks(self):
        cliff = {(1, y, z): "dirt" for y in (63, 64, 65) for z in (-1, 0, 1)}
        world = _BarrierWorld(
            {(0, 63, 0): "grass_block", (0, 63, 1): "dirt"} | cliff,
            (8, 66, 0), lambda w: block_cell(w.st["pos"]) == (1, 66, 0), items={"cobblestone": 2},
        )
        ex, state, route = self._route(world, "bee_nest")
        drive(route, ex)
        self.assertEqual(block_cell(state.pos), world.anchor)
        self.assertEqual([args["pos"] for op, args in world.calls if op == "place"], [[0, 64, 1], [0, 65, 0]])
        self.assertNotIn("dig", ex.acts)

    def test_two_block_ditch_has_verified_far_bank_before_bridging(self):
        world = _BarrierWorld(
            {(x, 63 if x in (0, 3) else 61, 0): "stone" for x in range(4)},
            (8, 64, 0), lambda w: block_cell(w.st["pos"]) == (3, 64, 0), items={"cobblestone": 2},
        )
        ex, state, route = self._route(world, "village")
        drive(route, ex)
        self.assertEqual(block_cell(state.pos), world.anchor)
        self.assertEqual([args["pos"] for op, args in world.calls if op == "place"], [[1, 63, 0], [2, 63, 0]])
        self.assertFalse(world.st["sneaking"])

    def test_surface_outpost_cuts_only_observed_dirt_and_stone_in_short_wall(self):
        world = _BarrierWorld(
            {(x, 63, 0): "stone" for x in range(3)} | {(1, 64, 0): "dirt", (1, 65, 0): "stone"},
            (8, 64, 0), lambda w: block_cell(w.st["pos"]) == (2, 64, 0), items={"stone_pickaxe": 1},
        )
        ex, state, route = self._route(world, "pillager_outpost")
        drive(route, ex)
        self.assertEqual(block_cell(state.pos), world.anchor)
        self.assertEqual([args["pos"] for op, args in world.calls if op == "dig"], [[1, 65, 0], [1, 64, 0]])

    def test_open_water_without_far_bank_cools_with_specific_reason(self):
        world = _BarrierWorld(
            {(0, 63, 0): "stone"} | {(x, 63, 0): "water" for x in range(1, 8)},
            (8, 64, 0), lambda _: False, items={"cobblestone": 20},
        )
        ex, state, route = self._route(world, "bee_nest")
        with self.assertRaisesRegex(LandmarkRouteBlocked, "短坡、短沟对岸或可挖短障"):
            drive(route, ex)
        self.assertTrue(landmark_route_cooling(state, state.st, "bee_nest", memo_for(state)))
        self.assertFalse({"dig", "place"} & set(ex.acts))

    def test_lush_cave_at_y20_reuses_buried_stairs(self):
        anchor = (3, 20, 0)
        blocks = {(x, y, z): "stone" for x in range(-3, 10) for z in range(-4, 5) for y in range(18, 38)}
        blocks.update({(x, y, z): "cave_air" for x in range(2, 8) for z in range(-2, 3) for y in (20, 21)})
        blocks[anchor] = "moss_block"
        world = BiomeWorld(pos=(0.5, 38, 0.5), blocks=blocks, items={"iron_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("lush_caves", anchor)
        drive(goto_known_landmark_or_biome(ex, state, "lush_caves", strict_cave_entry=True), ex, max_steps=500)
        ((_, stairs, complete),) = memo.landmark_accesses("lush_caves")
        self.assertTrue(complete)
        self.assertIn("dig", ex.acts)
        self.assertEqual(stairs[0], (0, 38, 0))
        self.assertLessEqual(block_cell(state.pos)[1], 22)
        self.assertEqual(block_cell(state.pos), stairs[-1])
