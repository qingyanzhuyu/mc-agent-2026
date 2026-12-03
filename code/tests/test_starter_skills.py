import unittest
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.starter_skills import MineStone, reset_world_memo
from mcagent.runtime import Replan
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import WorldResourceMemo
from tests.test_loop_soak import RichGridWorld


class StoneWorld(RichGridWorld):
    def __init__(self, blocks, *, failures=None, landings=None):
        super().__init__(blocks=blocks, items={"wooden_pickaxe": 1})
        self.st["held"] = {"name": "wooden_pickaxe"}
        self.failures = failures or {}
        self.landings = landings or {}
        self.moves = []
        self.stone_scans = []

    def find_blocks(self, types=None, radius=16, limit=20):
        found = super().find_blocks(types=types, radius=radius, limit=limit)
        if types and "stone" in types:
            self.stone_scans.append(tuple(self.st["pos"]))
            # API §3.3: surrounded stone is not exposed until a neighbor is removed.
            found["blocks"] = [b for b in found["blocks"] if self._exposed(*b["pos"])]
        return found

    def _exposed(self, x, y, z):
        return any(self.blocks.get(p, "air") == "air" for p in (
            (x - 1, y, z), (x + 1, y, z), (x, y - 1, z),
            (x, y + 1, z), (x, y, z - 1), (x, y, z + 1),
        ))

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        key = tuple(pos)
        self.moves.append((key, timeout))
        if err := self.failures.get(key):
            raise err
        return super().move_to(x, z, y=y, entity_id=entity_id, rng=rng,
                               pos=self.landings.get(key, pos), timeout=timeout, stop_on=stop_on)


class MineStoneFurnaceLeaseTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    @staticmethod
    def _lease(state, pos):
        lease_book_for(state).register_lease(pos, input_item="beef", count=2, consumer="gather_food")

    @staticmethod
    def _stair_world(leased, stone):
        blocks = {(x, y, z): "terracotta" for x in range(-3, 4)
                  for y in range(60, 64) for z in range(-3, 4)}
        # Test lease protection independently of the observed station-block guard.
        blocks.update({leased: "terracotta", stone: "stone"})
        return StoneWorld(blocks)

    def test_surface_does_not_dig_at_a_leased_coordinate(self):
        leased, spare = (1, 64, 0), (0, 64, 2)
        world = StoneWorld({leased: "stone", spare: "stone"})
        ex, state = world.session()
        # The lease can outlive a replaced block until the station is re-observed.
        self._lease(state, leased)

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.blocks.get(leased), "stone")
        self.assertNotIn(spare, world.blocks)
        self.assertEqual(state.count("cobblestone"), 1)

    def test_shallow_approach_skips_the_leased_stance(self):
        leased, stone = (1, 63, 0), (2, 62, 0)
        world = StoneWorld({stone: "stone", (1, 62, 0): "terracotta", (2, 62, 1): "terracotta"})
        ex, state = world.session()
        self._lease(state, leased)

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves[0][0], (2.5, 63.0, 1.5))
        self.assertEqual(state.count("cobblestone"), 1)

    def test_first_stair_avoids_leased_column_at_every_checked_height(self):
        for y in range(63, 67):
            with self.subTest(y=y):
                leased, stone = (1, y, 0), (-1, 62, 0)
                world = self._stair_world(leased, stone)
                ex, state = world.session()
                self._lease(state, leased)

                drive(MineStone(count=1), ex, state)

                self.assertEqual(world.moves[0][0], (-0.5, 63.0, 0.5))
                self.assertFalse(any(op == "dig" and opts["pos"][0] == 1 and opts["pos"][2] == 0
                                     for op, opts in world.calls))
                self.assertEqual(world.blocks.get(leased), "terracotta")
                self.assertEqual(state.count("cobblestone"), 1)

    def test_stair_turns_before_clearing_a_leased_later_step(self):
        leased, stone = (2, 63, 0), (1, 62, 1)
        world = self._stair_world(leased, stone)
        ex, state = world.session()
        self._lease(state, leased)

        drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves[0][0], (1.5, 63.0, 0.5))
        self.assertNotIn((2.5, 62.0, 0.5), [pos for pos, _ in world.moves])
        self.assertFalse(any(op == "dig" and opts["pos"][0] == 2 and opts["pos"][2] == 0
                             for op, opts in world.calls))
        self.assertEqual(world.blocks.get(leased), "terracotta")
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stair_abandons_clearance_when_a_lease_appears_between_digs(self):
        first_cut, leased, stone = (1, 65, 0), (1, 64, 0), (-1, 62, 0)
        world = self._stair_world(leased, stone)
        world.blocks[first_cut] = "terracotta"
        ex, state = world.session()

        def run():
            for step in MineStone(count=1).run(ex, state):
                yield step
                if step["op"] == "dig" and tuple(step["pos"]) == first_cut:
                    self._lease(state, leased)

        drive(run(), ex)

        self.assertNotIn(first_cut, world.blocks)
        self.assertEqual(world.blocks.get(leased), "terracotta")
        self.assertEqual(world.moves[0][0], (-0.5, 63.0, 0.5))
        self.assertEqual(state.count("cobblestone"), 1)


class MineStoneStopLossTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_two_remote_failures_switch_to_deep_stair_and_stop_at_quota(self):
        first, neighbor, second, spare = (6, 64, 0), (6, 64, 3), (0, 64, 10), (16, 64, 1)
        blocks = {(x, y, z): "terracotta" for x in range(-1, 11)
                  for y in range(54, 64) for z in range(-1, 2)}
        deep_stone, extra = (9, 55, 0), (9, 54, 0)
        blocks.update(dict.fromkeys((first, neighbor, second, spare, deep_stone, extra), "stone"))
        world = StoneWorld(blocks, failures={first: ReadTimeout(), second: ApiError("read_timeout")})
        ex, state = world.session()

        steps = drive(MineStone(count=1), ex, state)

        self.assertEqual([s["error_code"] for s in steps if "error_code" in s], ["timeout", "read_timeout"])
        self.assertEqual([op for op, _ in world.calls].count("stop"), 2)
        self.assertEqual(world.moves, [(first, 12.0), (second, 12.0)] + [
            ((i + 0.5, 64.0 - i, 0.5), 8.0) for i in range(1, 9)
        ])
        self.assertEqual(tuple(steps[-1]["pos"]), deep_stone)
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertEqual(world.blocks[extra], "stone")
        self.assertEqual(world.stone_scans, [(0.5, 64.0, 0.5)] + [
            (i + 0.5, 64.0 - i, 0.5) for i in range(1, 9)
        ])

    def test_remote_cluster_survives_new_stance_and_skill_for_180_seconds(self):
        first, neighbor, outside = (6, 64, 0), (6, 63, 2), (8, 64, 2)
        # The tape preserves the error text but not the ReadTimeout exception cause.
        world = StoneWorld({first: "stone"}, failures={
            first: ApiError("network", "ReadTimeout: HTTPConnectionPool: Read timed out."),
            neighbor: ApiError("path_not_found"),
        })
        ex, state = world.session()
        now = 0.0
        memo = WorldResourceMemo(clock=lambda: now)
        with patch("mcagent.loop.starter_skills.memo_for", return_value=memo):
            skill = MineStone(count=1)
            self.assertFalse(skill.step(ex, state))
            self.assertEqual(skill.last["error_code"], "read_timeout")
            skill.abort()  # Safety may abort before the generator resumes.
            del world.blocks[first]
            world.blocks.update(dict.fromkeys((neighbor, outside), "stone"))
            world.st["pos"] = [-5.5, 64.0, 0.5]
            now = 179.0
            # A Manhattan distance of four is outside the first cluster.
            skill = MineStone(count=1)
            self.assertFalse(skill.step(ex, state))
            skill.abort()
            self.assertEqual(world.moves, [(first, 12.0), (outside, 12.0)])
            del world.blocks[outside]
            world.st["pos"] = [-5.5, 64.0, 0.5]
            with self.assertRaises(Replan):
                drive(MineStone(count=1), ex, state)
            self.assertEqual(world.moves, [(first, 12.0), (outside, 12.0)])
            now = 180.0
            with self.assertRaises(Replan):
                drive(MineStone(count=1), ex, state)
            self.assertEqual(world.moves[2:], [(neighbor, 12.0)])

    def test_successful_approach_resets_failure_streak(self):
        first, second, third, fourth = ((x, 64, 0) for x in (6, 10, 14, 18))
        world = StoneWorld(dict.fromkeys((first, second, third, fourth), "stone"),
                           failures=dict.fromkeys((first, third), ApiError("path_not_found")),
                           landings={second: (8.5, 64.0, 0.5), fourth: (16.5, 64.0, 0.5)})
        ex, state = world.session()

        drive(MineStone(count=2), ex, state)

        self.assertEqual(world.moves, [(p, 12.0) for p in (first, second, third, fourth)])
        self.assertEqual(state.count("cobblestone"), 2)

    def test_stone_scan_reused_until_candidates_are_exhausted(self):
        first, second, hidden = (1, 64, 0), (0, 64, 2), (2, 64, 0)
        blocks = dict.fromkeys((first, second, hidden), "stone")
        blocks.update(dict.fromkeys(((3, 64, 0), (2, 63, 0), (2, 65, 0), (2, 64, -1), (2, 64, 1)), "dirt"))
        world = StoneWorld(blocks)
        ex, state = world.session()

        drive(MineStone(count=3), ex, state)

        scans_and_digs = [(op, opts.get("pos")) for op, opts in world.calls
                          if op == "dig" or (op == "find_blocks" and "stone" in (opts["types"] or ()))]
        self.assertEqual(scans_and_digs, [("find_blocks", None), ("dig", list(first)), ("dig", list(second)),
                                         ("find_blocks", None), ("dig", list(hidden))])
        self.assertEqual(state.count("cobblestone"), 3)

    def test_stone_scan_refreshes_only_past_four_horizontal_blocks(self):
        first, second = (6, 64, 0), (8, 64, 1)
        for x, expected_scans in ((4.5, 1), (5.5, 2)):
            with self.subTest(x=x):
                world = StoneWorld(dict.fromkeys((first, second), "stone"),
                                   landings={first: (x, 64.0, 0.5)})
                ex, state = world.session()

                drive(MineStone(count=2), ex, state)

                self.assertEqual(len(world.stone_scans), expected_scans)
                self.assertEqual(state.count("cobblestone"), 2)

    def test_stair_timeout_does_not_continue_from_unreached_step(self):
        first_step = (1.5, 63.0, 0.5)
        blocks = {(1, 62, 0): "terracotta", (1, 63, 0): "terracotta",
                  (2, 61, 0): "terracotta", (2, 62, 0): "terracotta"}
        world = StoneWorld(blocks, failures={first_step: ApiError("timeout")})
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "附近未找到可安全挖掘"):
            drive(MineStone(count=1), ex, state)

        self.assertEqual(world.moves, [(first_step, 8.0)])
        self.assertEqual(world.blocks[(2, 62, 0)], "terracotta")

    def test_deep_stair_rejects_void_or_fluid_underfoot_and_gravity_or_fluid_above(self):
        for hazard, cell in (("air", (7, 56, 0)), ("flowing_water", (7, 56, 0)),
                             ("red_sand", (7, 60, 0)), ("lava", (7, 60, 0))):
            with self.subTest(hazard=hazard):
                blocks = {(x, y, 0): "terracotta" for x in range(11) for y in range(54, 64)}
                blocks[cell] = hazard
                world = StoneWorld(blocks)
                ex, state = world.session()

                with self.assertRaisesRegex(Replan, "附近未找到可安全挖掘"):
                    drive(MineStone(count=1), ex, state)

                # The lava also borders step 6's head clearance, so it must stop one step earlier.
                first_unsafe_step = 6 if hazard == "lava" else 7
                self.assertEqual(world.moves, [
                    ((i + 0.5, 64.0 - i, 0.5), 8.0) for i in range(1, first_unsafe_step)
                ])
                self.assertEqual(world.blocks[(first_unsafe_step, 64 - first_unsafe_step, 0)], "terracotta")
                if first_unsafe_step == 6:
                    self.assertEqual(world.blocks[(7, 57, 0)], "terracotta")
