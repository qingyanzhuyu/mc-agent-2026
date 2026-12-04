"""A confirmed dig through a peephole does not imply collection."""
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import SmeltIron, _cave_band, _session_excluded_for
from mcagent.skills.iron_trip import MIN_EXIT_USES
from mcagent.skills.ore_tunnel import approach_short_ore
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for

from test_ore_ledger_long_mine import TripWorld


class TunnelWorld(TripWorld):
    def __init__(self, *, x=3, y=16, wall=2, bypass=False, uses=131):
        super().__init__(items={"stone_pickaxe": 1}, y=y, uses=uses)
        self.ore = (x, y + 1, 0)
        self.sibling = (x, y, 0)
        self.scan_y_max = y
        self.blocks = {(i, y - 1, 0): "stone" for i in range(x + 2)}
        self.blocks.update({(i, h, 0): "stone" for i in range(1, wall + 1) for h in (y, y + 1)})
        self.blocks.update({(i, y + 2, 0): "stone_bricks" for i in range(1, wall + 1)})
        if bypass:
            self.blocks.update({(i, y - 1, 1): "stone" for i in range(x + 1)})
        self.blocks.update({self.ore: "iron_ore", self.sibling: "deepslate_iron_ore"})
        self.iron_attempts = []
        self.drops = set()
        self.miss = set()

    def find_blocks(self, *args, **kwargs):
        result = super().find_blocks(*args, **kwargs)
        if isinstance(result["blocks"], list):
            if self.st["pos"][1] > self.scan_y_max:
                result["blocks"] = []
            elif self.ore in self.blocks:
                result["blocks"] = [row for row in result["blocks"] if tuple(row["pos"]) != self.sibling]
        return result

    def move_to(self, *args, pos=None, **kwargs):
        src = tuple(map(math.floor, self.st["pos"]))
        dst = tuple(map(math.floor, pos)) if pos is not None else ()
        if not dst or abs(src[0] - dst[0]) + abs(src[2] - dst[2]) > 1 or abs(src[1] - dst[1]) > 1:
            raise ApiError("path_not_found", "fixture: not a short step")
        for x, y, z in (src, dst):
            if (self.blocks.get((x, y - 1, z)) != "stone" or
                    any((x, h, z) in self.blocks for h in range(y, max(src[1], dst[1]) + 2))):
                raise ApiError("path_not_found", "fixture: missing floor or 2-block headroom")
        result = super().move_to(*args, pos=pos, **kwargs)
        for cell in self.drops.copy():
            if self._can_pickup(cell) and cell not in self.miss:
                self._collect_drop(cell)
        return result

    def _can_pickup(self, cell):
        x, y, z = map(math.floor, self.st["pos"])
        bx, by, bz = cell
        return abs(bx - x) + abs(bz - z) <= 1 and abs(by - y) <= 1

    def _collect_drop(self, cell):
        self.drops.remove(cell)
        self.items["raw_iron"] = self.items.get("raw_iron", 0) + 1

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        is_ore = cell in (self.ore, self.sibling)
        if not is_ore:
            assert not collect
        used = tool or ("iron_pickaxe" if self.items.get("iron_pickaxe") else self.held)
        assert used in ("stone_pickaxe", "iron_pickaxe")
        self._need(used)
        self.held = used
        if used == "stone_pickaxe":
            assert self.uses > 0
            self.uses -= 1
        result = GridWorld.dig(self, pos, collect=False, stop_on=stop_on)
        self.calls[-1][1]["tool"] = tool
        result["tool"] = used
        if is_ore:
            self.iron_attempts.append((cell, tuple(map(math.floor, self.st["pos"]))))
            self.drops.add(cell)
            result["gained"] = {}
            if collect and self._can_pickup(cell) and cell not in self.miss:
                self._collect_drop(cell)
                result["gained"] = {"raw_iron": 1}
        return result


def dig_moves(world):
    return [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "move_to")]


class IronShortTunnelTests(unittest.TestCase):
    def setUp(self):
        zones = patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])
        zones.start()
        self.addCleanup(zones.stop)

    def shortcut(self, world, *, excluded=()):
        ex, state = world.session()
        steps = drive(approach_short_ore(ex, state, world.ore, world.blocks[world.ore], excluded=excluded), ex)
        return steps, state

    def test_breaks_both_wall_levels_and_walks_before_mining_head_height_ore(self):
        world = TunnelWorld()
        ex, state = world.session()
        excluded = _session_excluded_for(ex.client, state)
        excluded.points.add(world.ore)
        excluded.walk_failed.add(world.ore)
        excluded.caves.add(_cave_band(world.ore))
        voxel_cache_for(state).mark_unreachable("smelt_iron", world.ore, dimension="overworld",
                                                stance_cell=(0, 16, 0))
        drive(SmeltIron(count=1)._collect(ex, state), ex)

        self.assertEqual(dig_moves(world), [
            ("dig", (1, 17, 0)), ("dig", (1, 16, 0)), ("move_to", (1.5, 16.0, 0.5)),
            ("dig", (2, 17, 0)), ("dig", (2, 16, 0)), ("move_to", (2.5, 16.0, 0.5)),
            ("dig", world.ore), ("dig", world.sibling),
        ])
        self.assertEqual(world.iron_attempts[0], (world.ore, (2, 16, 0)))
        self.assertEqual(state.count("raw_iron"), 2)
        self.assertFalse(world.drops)

    def test_short_tunnel_names_cheap_pick_without_spending_exit_reserve(self):
        for uses, wall_tool in ((131, "stone_pickaxe"), (MIN_EXIT_USES, "iron_pickaxe")):
            with self.subTest(uses=uses):
                world = TunnelWorld(uses=uses)
                world.items["iron_pickaxe"] = 1
                world.held = "iron_pickaxe"
                world.blocks[(1, 17, 0)] = "deepslate"

                _, state = self.shortcut(world)

                picks = {tuple(args["pos"]): args["tool"] for op, args in world.calls if op == "dig"}
                self.assertEqual(picks, {
                    (1, 17, 0): wall_tool, (1, 16, 0): wall_tool,
                    (2, 17, 0): wall_tool, (2, 16, 0): wall_tool,
                    world.ore: None, world.sibling: None,
                })
                self.assertEqual(state.count("raw_iron"), 2)
                if wall_tool == "iron_pickaxe":
                    self.assertEqual(world.uses, MIN_EXIT_USES)

    def test_dry_bypass_walks_to_pickup_range_and_does_not_cut_wall(self):
        world = TunnelWorld(bypass=True)
        _, state = self.shortcut(world)
        self.assertEqual([pos for op, pos in dig_moves(world) if op == "dig"], [world.ore, world.sibling])
        self.assertEqual(state.count("raw_iron"), 2)

    def test_rejects_hazards_and_cuts_beyond_budget(self):
        for hazard in ("water", "air", "bedrock", "gravel", "hostile", "protected", "overbudget"):
            with self.subTest(hazard=hazard):
                world = TunnelWorld(x=7, wall=5 if hazard == "overbudget" else 4)
                excluded = ()
                if hazard == "hostile":
                    world.st["nearest_hostile"] = {"name": "creeper", "dist": 8.0}
                elif hazard == "protected":
                    excluded = ((1, 16, 0),)
                elif hazard != "overbudget":
                    cell = (1, 18 if hazard == "gravel" else 15, 0)
                    world.blocks[cell] = hazard
                _, state = self.shortcut(world, excluded=excluded)
                self.assertEqual(dig_moves(world), [])
                self.assertEqual(state.count("raw_iron"), 0)

    def test_four_wall_columns_fit_eight_cuts(self):
        world = TunnelWorld(x=5, wall=4)
        _, state = self.shortcut(world)
        self.assertEqual(len([pos for op, pos in dig_moves(world) if op == "dig"]), 10)
        self.assertEqual(state.count("raw_iron"), 2)

    def test_water_after_first_cut_stops_before_next_action(self):
        world = TunnelWorld()
        dig = world.dig

        def flood(pos, **kwargs):
            result = dig(pos, **kwargs)
            world.blocks[tuple(pos)] = "water"
            return result

        world.dig = flood
        with self.assertRaises(Replan):
            self.shortcut(world)
        self.assertEqual(dig_moves(world), [("dig", (1, 17, 0))])
        self.assertIn(world.ore, world.blocks)

    def test_collection_rescans_after_empty_pickup_and_can_mine_neighbor(self):
        world = TunnelWorld()
        world.miss.add(world.ore)
        ex, state = world.session()
        steps = drive(SmeltIron(count=1)._collect(ex, state), ex)
        self.assertTrue(any(step.get("error_code") == "drop_uncollected" for step in steps))
        self.assertEqual([cell for cell, _ in world.iron_attempts], [world.ore, world.sibling])
        self.assertEqual(state.count("raw_iron"), 1)

    def test_long_collection_uses_shortcut_before_descent_and_preserves_return_reserve(self):
        for uses in (131, 1):
            with self.subTest(uses=uses):
                world = TunnelWorld(uses=uses)
                world.items["raw_iron"] = 9
                ex, state = world.session()
                skill = SmeltIron(count=12)
                skill._begin_trip(ex, state, state.st)
                skill._trip_smelted = 1
                flow = skill._collect_long(ex, state, _session_excluded_for(ex.client, state))
                with patch.object(skill, "_trip_checkpoint", return_value=iter(())):
                    if uses == 131:
                        drive(flow, ex)
                        self.assertEqual(skill._trip_total(state), 12)
                        self.assertEqual(skill._trip_route((0, 16, 0), (2, 16, 0)), [(1, 16, 0), (2, 16, 0)])
                    else:
                        with self.assertRaises(EnvBlocked):
                            drive(flow, ex)
                        self.assertEqual(dig_moves(world), [])

    def test_high_shaft_stops_after_shortcut_funds_first_pick(self):
        world = TunnelWorld(y=40)
        world.items["raw_iron"] = 2
        ex, state = world.session()
        skill = SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        skill._trip_high_shaft = True
        with patch.object(skill, "_trip_checkpoint", return_value=iter(())):
            drive(skill._trip_sweep(ex, state, set(), iron_only=True, max_mine=6,
                                    short_attempts={}, exclusions=_session_excluded_for(ex.client, state)), ex)
        self.assertEqual(world.iron_attempts, [(world.ore, (2, 40, 0))])
        self.assertEqual(state.count("raw_iron"), 3)
