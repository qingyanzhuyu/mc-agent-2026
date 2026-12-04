"""Iron selection with observed ore and scripted movement receipts, without a server."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import SmeltIron
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_iron import ProspectingWorld


class IronOreWalkabilityTests(unittest.TestCase):
    def test_high_surface_prospects_without_walking_to_deep_ore(self):
        deep = [(x, 32, 0) for x in range(1, 5)]
        world = ProspectingWorld(
            blocks={**dict.fromkeys(deep, "iron_ore"), (0, 94, 0): "stone",
                    (1, 93, 0): "stone", (1, 94, 0): "stone", (2, 94, 0): "iron_ore"},
            exposed_after={(2, 94, 0): (1, 94, 0)},
        )
        world.st["pos"][1] = 95.0
        ex, state = world.session()
        skill = SmeltIron(count=1)
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])

        steps = drive(skill._collect(ex, state), ex)
        self.assertEqual([s["pos"] for s in steps if s["op"] == "dig"], [[1, 94, 0], [2, 94, 0]])
        self.assertEqual([s["route_target"] for s in steps if s["op"] == "move_to"], [[1.5, 94, 0.5]])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_high_cliff_is_collected_before_deep_cave(self):
        cliff, deep = (6, 93, 0), (0, 35, 1)
        world = ProspectingWorld(blocks={deep: "iron_ore", cliff: "iron_ore", (4, 92, 0): "stone"})
        world.st["pos"][1] = 95.0
        ex, state = world.session()
        skill = SmeltIron(count=1)
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [list(cliff)])

        move = world.move_to
        with patch.object(world, "move_to", side_effect=lambda *_, **__: move(pos=[4.5, 93, 0.5])):
            steps = drive(skill._collect(ex, state), ex)
        self.assertEqual([s["route_target"] for s in steps if s["op"] == "move_to"], [[6.5, 93, 0.5]])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_horizontal_tier_boundaries_and_air_face_preference(self):
        wall = {(3, 96, 0): "glass", (3, 94, 0): "stone", (2, 95, 0): "stone",
                (4, 95, 0): "stone", (3, 95, -1): "stone", (3, 95, 1): "stone"}
        ores = [(3, 95, 0), (12, 95, 0), (32, 101, 0), (33, 95, 0), (48, 107, 0), (49, 95, 0)]
        world = ProspectingWorld(blocks={**dict.fromkeys(ores, "iron_ore"), **wall})
        world.st["pos"][1] = 95.0
        ex, state = world.session()
        actual = SmeltIron()._ore_candidates(ex, state, radius=64)
        self.assertEqual(actual[0], [12, 95, 0])
        self.assertLess(actual.index([32, 101, 0]), actual.index([33, 95, 0]))
        self.assertLess(actual.index([48, 107, 0]), actual.index([49, 95, 0]))

    def test_vertical_limits_apply_to_memo_only_ore(self):
        for y, cap in ((58, 14), (57, 20)):
            with self.subTest(y=y):
                edge, beyond = (2, y - cap, 0), (2, y - cap - 1, 0)
                world = ProspectingWorld()
                world.st["pos"][1] = float(y)
                ex, state = world.session()
                for cell in (edge, beyond):
                    memo_for(state).record_seen("iron_ore", "iron_ore", cell, dimension="overworld")
                self.assertEqual(SmeltIron()._ore_candidates(ex, state, radius=64), [list(edge)])

    def test_surface_exception_requires_nearby_connected_shaft(self):
        ore, off_route, too_deep = (45, 51, 1), (12, 51, 1), (49, 49, 0)
        world = ProspectingWorld(blocks=dict.fromkeys((ore, off_route, too_deep), "iron_ore"))
        world.st["pos"] = [30.5, 70.0, 0.5]
        ex, state = world.session()
        trail = [(x + 0.5, 100.0 - x, 0.5) for x in range(61)]
        memo = memo_for(state)
        memo.set_mine_shaft(trail[0], lowest_pos=trail[-1])
        skill = SmeltIron()
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])
        record_mine_trail(state, trail, scope=state.world_scope())
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [list(ore)])
        world.st["pos"][2] = 17.5
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])
        world.st["pos"][2] = 0.5
        memo.set_mine_shaft((0, 100, 4), lowest_pos=trail[-1])
        self.assertEqual(skill._ore_candidates(ex, state, radius=64), [])

    def test_failed_walk_blocks_new_cave_members_but_not_next_band_or_reachable_ore(self):
        first, sibling, next_band = (-2, 38, -2), (-14, 39, -11), (-10, 40, -2)
        for code in ("path_not_found", "stalled", "read_timeout"):
            with self.subTest(code=code):
                world = ProspectingWorld(blocks={first: "iron_ore", (-1, 46, -1): "stone"})
                world.st["pos"][1] = 53.0
                ex, state = world.session()
                skips = []

                def collect():
                    for step in SmeltIron(count=1)._collect(ex, state):
                        if step["op"] == "ore_route_skip":
                            skips.append(step)
                        yield step

                with patch.object(world, "move_to", side_effect=ApiError(code, "scripted route failure")) as move:
                    with self.assertRaises(EnvBlocked):
                        drive(collect(), ex)
                    self.assertEqual(move.call_count, 1)

                self.assertEqual([step.get("cave_band") for step in skips], [(-1, -1, 4)])

                # First observed after the failure and outside the old 3.5-block vein rule.
                world.blocks.update({sibling: "iron_ore", next_band: "iron_ore"})
                self.assertEqual(SmeltIron()._ore_candidates(ex, state, radius=64), [list(next_band)])
                world.blocks.pop(next_band)
                memo_for(state).mark_depleted(next_band, dimension="overworld", category="iron_ore")
                with patch.object(world, "move_to", side_effect=AssertionError("retried failed cave")):
                    with self.assertRaises(EnvBlocked):
                        drive(SmeltIron(count=1)._collect(ex, state), ex)
                    world.st["pos"] = [-12.5, 39.0, -10.5]
                    drive(SmeltIron(count=1)._collect(ex, state), ex)
                self.assertEqual(state.count("raw_iron"), 1)

    def test_preempted_walk_does_not_poison_cave(self):
        ore = (-2, 38, -2)
        world = ProspectingWorld(blocks={ore: "iron_ore", (-1, 46, -1): "stone"})
        world.st["pos"][1] = 53.0
        ex, state = world.session()
        with patch.object(world, "move_to", side_effect=ApiError("interrupted", "hurt")):
            with self.assertRaisesRegex(Replan, "interrupted"):
                drive(SmeltIron(count=1)._collect(ex, state), ex)
        self.assertEqual(SmeltIron()._ore_candidates(ex, state), [list(ore)])
