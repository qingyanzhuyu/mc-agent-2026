import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron_lava import FillLavaBucket
from mcagent.skills.lava_tunnel import LavaTunnel, underground_lava_sources
from mcagent.skills.nether import MineObsidian
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.surface_return import is_underground
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class Cave(ScriptedWorld):
    def __init__(self, blocks, source=None, *, other_sources=(), **items):
        super().__init__(pos=(0.5, -30, 0.5), blocks={**blocks, (0, -28, 0): "stone"}, items=items)
        self.st.update(dimension="overworld", is_day=True)
        self.held = None
        self.source = source
        self.sources = (*other_sources, source) if source is not None else other_sources
        for cell in self.sources:
            self.blocks[cell] = "lava"

    def get_block(self, pos):
        block = super().get_block(pos)
        if (tuple(pos) in self.sources and block["name"] == "lava") or block["name"] == "water":
            block["properties"] = {"level": "0"}
        return block

    def find_blocks(self, types=None, **_):
        if types and "lava" in types:
            return {"blocks": [{"pos": cell, **self.get_block(cell)} for cell in self.sources
                               if self.blocks.get(cell) == "lava"]}
        return {"blocks": []}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for item in inv["items"]:
            if item["name"] == "diamond_pickaxe":
                item["durability"] = [80, 1561]
        inv["held"] = next((item for item in inv["items"] if item["name"] == self.held), None)
        return inv

    def equip(self, item, slot="hand", *, stop_on=None):
        receipt = super().equip(item, slot, stop_on=stop_on)
        self.held = item
        return receipt

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        x, y, z = cell = block_cell(pos)
        px, py, pz = block_cell(self.st["pos"])
        assert rng == 0 and abs(x - px) + abs(z - pz) == 1 and abs(y - py) <= 1, (cell, self.st["pos"])
        assert self.blocks.get((x, y - 1, z)) == "stone", cell
        for cy in range(y, max(y, py) + 2):
            block = self.blocks.get((x, cy, z), "air")
            clear = ("air", "leaf_litter", "short_grass") if cy != y + 1 else ("air",)
            assert block in clear, (x, cy, z, block)
        return super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)

    def expect_fill(self):
        def fill(world, *, pos, item, **_):
            assert tuple(pos) == world.source and item == "bucket"
            world.items.update(bucket=0, lava_bucket=1)
            del world.blocks[world.source]
            return {"changed": True}

        self.queue("interact", fill)
        self.queue("advancements", {"ready": True, "advancements": []})


def _stair_terrain():
    blocks = {(x, -31 - min(x, 6), 0): "stone" for x in range(16)}
    # Mixed open cave and rock: each descent needs a clear third cell for the reverse step.
    for x in range(1, 7):
        y = -30 - x
        blocks.update({(x, y, 0): "stone", (x, y + 1, 0): "stone", (x, y + 2, 0): "stone"})
    blocks.update({(8, -36, 0): "stone", (8, -35, 0): "stone"})
    return blocks


class UndergroundLavaTests(unittest.TestCase):
    def test_natural_cave_skips_surface_landmark_without_cooling_it(self):
        world = Cave({(0, -31, 0): "stone"}, bucket=1)
        del world.blocks[0, -28, 0]
        world.blocks[0, -22, 0] = "packed_ice"
        ex, state = world.session()
        self.assertFalse(is_underground(state))
        anchor = (12, 64, 0)
        memo = memo_for(state)
        memo.record_landmark("surface_lava", anchor)
        with self.assertRaises(EnvBlocked) as caught:
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "lava_source")
        self.assertEqual(ex.acts, [])
        self.assertFalse(memo.is_blocked(anchor, category="landmark"))

    def test_surface_label_alone_is_not_source_evidence(self):
        source = (4, -30, 0)
        world = Cave({(0, -31, 0): "stone"}, source)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", source)

        self.assertEqual(list(underground_lava_sources(ex, state, state.st, ())), [])
        self.assertEqual(list(underground_lava_sources(ex, state, state.st, (source,))), [source])

        memo.record_seen("lava_source", "lava", source)
        self.assertEqual(list(underground_lava_sources(ex, state, state.st, ())), [source])
        self.assertFalse(memo.is_blocked(source, category="landmark"))

    def test_cuts_stairs_to_source_fourteen_across_and_six_below(self):
        source = (14, -36, 0)
        world = Cave(_stair_terrain(), source, bucket=1, iron_pickaxe=1)
        world.expect_fill()
        ex, state = world.session()
        records = drive(FillLavaBucket(), ex, state)
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(block_cell(state.pos), (12, -36, 0))
        self.assertEqual([q["pos"][1] for op, q in world.calls if op == "move_to"][:6],
                         [-31, -32, -33, -34, -35, -36])
        self.assertEqual(world.blocks[(11, -37, 0)], "stone")  # Retreat footing remains intact.
        cuts = [q for op, q in world.calls if op == "dig"]
        self.assertGreater(len(cuts), 0)
        self.assertLessEqual(len(cuts), 24)
        self.assertTrue(any(r["op"] == "lava_tunnel" for r in records))
        world.assert_exhausted()

    def test_roofed_lava_above_surface_cutoff_uses_shallow_tunnel(self):
        source = (14, 58, 0)
        terrain = {(x, y + 94, z): name for (x, y, z), name in _stair_terrain().items()}
        terrain[(14, 62, 0)] = "stone"
        world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
        world.st["pos"] = [0.5, 64.0, 0.5]
        world.expect_fill()
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", source)

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(block_cell(state.pos), (12, 58, 0))
        self.assertEqual(world.blocks[(14, 62, 0)], "stone")  # No vertical break into the pool.
        world.assert_exhausted()

    def test_covered_lava_tunnel_walks_through_dry_ground_cover(self):
        source = (14, 77, 0)
        terrain = {(x, y + 113, z): name for (x, y, z), name in _stair_terrain().items()}
        terrain.update({(0, 83, 0): "leaf_litter", (9, 77, 0): "short_grass", (14, 81, 0): "stone"})
        world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
        world.st["pos"] = [0.5, 83, 0.5]
        world.expect_fill()
        ex, state = world.session()

        records = drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertTrue(any(row["op"] == "lava_tunnel" for row in records))
        self.assertIn((9, 77, 0), [block_cell(q["pos"]) for op, q in world.calls if op == "move_to"])
        self.assertEqual(world.blocks[9, 77, 0], "short_grass")
        world.assert_exhausted()

    def test_covered_lava_observed_at_dusk_waits_for_day_without_cooling_source(self):
        source = (14, 77, 0)
        terrain = {(x, y + 113, z): name for (x, y, z), name in _stair_terrain().items()}
        terrain[(14, 81, 0)] = "stone"
        world = Cave(terrain, source, bucket=1, water_bucket=1, iron_pickaxe=1)
        world.st.update(pos=[0.5, 83, 0.5], time_of_day=12527)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", source)
        find_blocks = world.find_blocks

        def scan_at_dusk(**kwargs):
            world.st.update(time_of_day=12607, is_day=True)  # Gateway is still reporting daytime.
            return find_blocks(**kwargs)

        skill = FillLavaBucket()
        with patch.object(world, "find_blocks", side_effect=scan_at_dusk):
            with self.assertRaises(EnvBlocked) as paused:
                drive(skill, ex, state)
        self.assertEqual(paused.exception.wake_on, "day")
        self.assertFalse(ex.acts)
        self.assertFalse(memo.is_blocked(source, category="landmark"))

        goal = GOAL_MAP["lava_bucket"]
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)
        planner.record_environment_block(skill, paused.exception, state)
        self.assertIn(goal.id, planner.blocked_targets(state, goal.id))

        world.st.update(time_of_day=1000, is_day=True)
        state.refresh_status(ex.client, max_age_s=0)
        self.assertNotIn(goal.id, planner.blocked_targets(state, goal.id))
        world.expect_fill()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(world.blocks[(14, 81, 0)], "stone")
        world.assert_exhausted()

    def test_high_landmark_uses_ten_block_fallback_when_no_lower_slope(self):
        source = (14, 84, 0)
        terrain = {(x, max(84, 96 - x) - 1, 0): "stone" for x in range(15)}
        terrain.update({(x, 96 - x, 0): "stone" for x in range(3, 13)})
        terrain[3, 94, 0] = "stone"  # Block the dry path along the tops of the cut columns.
        terrain[14, 88, 0] = "stone"
        world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
        world.st["pos"] = [0.5, 96, 0.5]
        world.expect_fill()
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", source)

        # The surface walker is already at its summit destination; exercise the fallback from there.
        with patch("mcagent.skills.iron_lava.walk_to_landmark_anchor", return_value=iter(())):
            drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        work = [(op, block_cell(q["pos"])) for op, q in world.calls if op in ("dig", "move_to")]
        self.assertEqual(work[:3], [("move_to", (1, 95, 0)), ("move_to", (2, 94, 0)), ("dig", (3, 94, 0))])
        self.assertEqual(world.blocks[14, 88, 0], "stone")
        self.assertFalse(memo_for(state).is_blocked(source, category="landmark"))
        world.assert_exhausted()

    def test_low_slope_uses_nearer_observed_source_instead_of_blocked_anchor(self):
        source, anchor = (14, 84, 0), (14, 84, 3)
        # The anchor is nearer at the summit, but the dry slope lands on the other side.
        terrain = {(x, max(84, 93 - x) - 1, 0): "stone" for x in range(13)}
        terrain.update({(0, 92 + z, z): "stone" for z in range(1, 4)})
        terrain.update({(14, 88, 0): "stone", (14, 88, 3): "stone", (14, 84, 2): "water"})
        world = Cave(terrain, source, other_sources=(anchor,), bucket=1, iron_pickaxe=1)
        world.st["pos"] = [0.5, 96, 3.5]
        world.expect_fill()
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", anchor)

        with patch("mcagent.skills.iron_lava.walk_to_landmark_anchor", return_value=iter(())):
            drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(block_cell(state.pos), (12, 84, 0))
        self.assertEqual(world.blocks[anchor], "lava")
        self.assertNotIn("dig", ex.acts)
        world.assert_exhausted()

    def test_walks_from_ten_blocks_above_to_seven_before_cutting(self):
        source = (9, 84, 3)
        terrain = {(0, 93 - z, z): "stone" for z in range(4)}
        # The direct route needs a cut even though the dry side slope reaches a lower start.
        terrain.update({(1, y, 0): "stone" for y in range(92, 96)})
        for x in range(1, 8):
            terrain.update({(x, y, 3): "stone" for y in range(90 - x, 94 - x)})
        terrain[9, 88, 3] = "stone"
        world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
        world.st["pos"] = [0.5, 94, 0.5]
        world.expect_fill()
        ex, state = world.session()

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        work = [(op, block_cell(q["pos"])) for op, q in world.calls if op in ("dig", "move_to")]
        self.assertEqual(work[:4], [
            ("move_to", (0, 93, 1)), ("move_to", (0, 92, 2)), ("move_to", (0, 91, 3)), ("dig", (1, 92, 3)),
        ])
        self.assertEqual(ex.acts.count("dig"), 21)
        world.assert_exhausted()

    def test_landmark_with_no_safe_descent_cools_only_the_tested_cell(self):
        source, neighbor, other = (14, 84, 0), (15, 84, 0), (25, 84, 0)
        terrain = {(0, 95, 0): "stone", (14, 88, 0): "stone", (1, 94, 0): "water"}
        world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
        world.st["pos"] = [0.5, 96, 0.5]
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", source)
        memo.record_seen("lava_source", "lava", neighbor)
        memo.record_seen("lava_source", "lava", other)

        with patch("mcagent.skills.iron_lava.walk_to_landmark_anchor", return_value=iter(())):
            with self.assertRaises(EnvBlocked) as caught:
                drive(FillLavaBucket(), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "safe_lava_access")
        self.assertEqual(ex.acts, [])  # No blind jump, cut, or fill.
        self.assertTrue(memo.is_blocked(source, category="landmark", error_code="no_safe_lava_access"))
        self.assertFalse(memo.lava_cooling(neighbor))
        self.assertFalse(memo.is_blocked(other, category="landmark"))
        self.assertEqual({entry.pos for entry in memo.query("lava_source")}, {neighbor, other})
        self.assertEqual({cell for pool in memo.lava_pools() for cell in pool.sources}, {source, neighbor, other})


    def test_fluid_ahead_or_above_causes_dry_detour(self):
        for fluid in ("lava", "water"):
            for y in (-30, -28):
                with self.subTest(fluid=fluid, y=y):
                    source, hazard = (8, -30, 0), (2, y, 0)
                    terrain = {(x, -31, z): "stone" for x in range(9) for z in range(-3, 4)}
                    terrain.update({hazard: fluid, (2, -30, 0): "stone"} if y == -28 else {hazard: fluid})
                    world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
                    world.expect_fill()
                    ex, state = world.session()
                    drive(FillLavaBucket(), ex, state)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertTrue(any(q["pos"][2] != 0.5 for op, q in world.calls if op == "move_to"))
                    self.assertEqual(world.blocks[hazard], fluid)
                    if y == -28:
                        self.assertEqual(world.blocks[(2, -30, 0)], "stone")
                    world.assert_exhausted()

    def test_failed_step_cools_that_source_without_forgetting_it(self):
        source = (8, -30, 0)
        world = Cave({(x, -31, 0): "stone" for x in range(9)}, source, bucket=1)
        world.queue("move_to", ApiError("path_not_found", "fixture"))
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        memo = memo_for(state)
        self.assertTrue(memo.lava_cooling(source))
        self.assertEqual(memo.query("lava_source"), [])
        self.assertEqual([cell for pool in memo.lava_pools() for cell in pool.sources], [source])

    def test_nothing_to_dig_only_advances_after_confirming_air(self):
        here, step, source = (0, -30, 0), (1, -30, 0), (8, -30, 0)
        cut = (1, -29, 0)
        for actual in ("air", "stone", "water"):
            with self.subTest(actual=actual):
                world = Cave({(0, -31, 0): "stone", (1, -31, 0): "stone", cut: "stone"},
                             source, iron_pickaxe=1)

                def late_break(world, *, pos, **_):
                    self.assertEqual(tuple(pos), cut)
                    world.blocks[cut] = actual
                    raise ApiError("nothing_to_dig", "block is air")

                world.queue("dig", late_break)
                ex, state = world.session()
                drive(LavaTunnel(ex, state, state.st)._step(here, step, source), ex)

                self.assertEqual(ex.acts, ["dig", "move_to"] if actual == "air" else ["dig"])
                self.assertEqual(block_cell(state.pos), step if actual == "air" else here)
                world.assert_exhausted()

    def test_nothing_to_dig_does_not_resume_a_preempted_step(self):
        here, step, source = (0, -30, 0), (1, -30, 0), (8, -30, 0)
        cut = (1, -29, 0)
        world = Cave({(0, -31, 0): "stone", (1, -31, 0): "stone", cut: "stone"},
                     source, iron_pickaxe=1)
        ex, state = world.session()

        def preempted_break(world, *, pos, **_):
            del world.blocks[tuple(pos)]
            ex._preempt_epoch += 1
            raise ApiError("nothing_to_dig", "block is air")

        world.queue("dig", preempted_break)
        with self.assertRaisesRegex(Replan, "抢占"):
            drive(LavaTunnel(ex, state, state.st)._step(here, step, source), ex)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(block_cell(state.pos), here)

    def test_budget_never_digs_a_twenty_fifth_block(self):
        source = (22, -30, 0)
        terrain = {(x, -31, 0): "stone" for x in range(23)}
        terrain.update({(x, y, 0): "stone" for x in range(1, 20) for y in (-30, -29)})
        world = Cave(terrain, source, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts.count("dig"), 24)
        self.assertNotIn("interact", ex.acts)

    def test_expired_time_budget_starts_no_further_actions(self):
        world = Cave(_stair_terrain(), (14, -36, 0), bucket=1, iron_pickaxe=1)
        clock = [0.0]

        def slow_cut(world, *, pos, collect, stop_on, tool=None):  # C-1627 names the pick
            clock[0] = 61.0
            return GridWorld.dig(world, pos, collect, stop_on=stop_on)

        world.queue("dig", slow_cut)
        ex, state = world.session()
        with patch("mcagent.skills.lava_tunnel.monotonic", side_effect=lambda: clock[0]), self.assertRaises(EnvBlocked):
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["dig"])

    def test_underground_casting_does_not_approach_the_source_without_water(self):
        world = Cave(_stair_terrain(), (14, -36, 0), diamond_pickaxe=1, bucket=2)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(MineObsidian(), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "water_bucket")
        self.assertEqual(ex.acts, [])

    def test_underground_casting_uses_the_same_stair_approach(self):
        source, water = (14, -36, 0), (14, -36, -1)
        world = Cave(_stair_terrain(), source, diamond_pickaxe=1, bucket=1, water_bucket=1)
        world.blocks[14, -37, -1] = "stone"
        world.passive_dig_drops = frozenset({"obsidian"})

        def pour(world, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (water, "water_bucket"))
            world.items.update(bucket=2, water_bucket=0)
            world.blocks[water] = "water"
            world.blocks[source] = "obsidian"
            return {"changed": True, "target": list(water)}

        def recover(world, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (water, "bucket"))
            world.items.update(bucket=1, water_bucket=1)
            del world.blocks[water]
            return {"changed": True}

        world.queue("interact", pour, recover)
        ex, state = world.session()
        records = drive(MineObsidian(), ex, state)
        self.assertTrue(any(r["op"] == "lava_tunnel" for r in records))
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertNotIn(source, world.blocks)
        world.assert_exhausted()

    def test_open_low_y_location_keeps_surface_navigation(self):
        anchor = (24, 64, 0)
        world = Cave({(0, -31, 0): "stone"}, bucket=1)
        del world.blocks[(0, -28, 0)]
        ex, state = world.session()
        memo_for(state).record_landmark("surface_lava", anchor)
        with patch("mcagent.skills.iron_lava.walk_to_landmark_anchor", side_effect=Replan("surface route")) as walk:
            with self.assertRaisesRegex(Replan, "surface route"):
                drive(FillLavaBucket(), ex, state)
        self.assertEqual(walk.call_args.kwargs["label"], "surface_lava")
        self.assertIs(walk.call_args.kwargs["surface"], True)
