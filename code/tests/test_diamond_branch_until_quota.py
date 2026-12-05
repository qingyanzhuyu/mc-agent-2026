import unittest
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.mining import MiningToolUnavailable
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_diamond import IRON, ProspectWorld


Y = -58
BOTTOM = (0, Y, 0)
SHAFT = [(0, Y + z, z) for z in range(4, -1, -1)]
# The shaft runs north; the ore exposure is beyond the first three rib groups.
ORES = [(x, Y + 1, -10) for x in (1, 2, 3)]


def fixture(*, start=SHAFT[0], wear=250):
    blocks = {(x, y, z): "deepslate" for x in range(-18, 19)
              for z in range(-13, 6) for y in range(Y - 1, Y + 7)}
    blocks.update(dict.fromkeys(ORES, "deepslate_diamond_ore"))
    for x, y, z in SHAFT:
        blocks[x, y, z] = blocks[x, y + 1, z] = blocks[x, y + 2, z] = "air"
    x, y, z = start
    blocks[x, y, z] = blocks[x, y + 1, z] = "air"
    world = ProspectWorld(start=(start[0] + .5, start[1], start[2] + .5), blocks=blocks,
                          exposures={(1, Y, -9): ORES})
    world.items["diamond"] = 1
    world.picks[IRON] = wear
    if wear == 250:
        world.items[IRON] = 2
        world.spare_iron = [250]
    ex, state = world.session()
    memo_for(state).set_mine_shaft(SHAFT[0], lowest_pos=BOTTOM, heading=(0, -1), route=SHAFT)
    return world, ex, state


class DiamondBranchUntilQuotaTests(unittest.TestCase):
    def test_enters_primary_bottom_and_mines_past_three_groups_until_four(self):
        world, ex, state = fixture()
        steps = drive(MineDiamond(count=4), ex, state, max_steps=800)
        moves = [tuple(map(floor, step["pos"])) for step in steps if step["op"] == "move_to"]
        self.assertEqual(moves[0], BOTTOM)
        self.assertEqual([tuple(step["pos"]) for step in steps
                          if step["op"] == "dig" and tuple(step["pos"]) in ORES], ORES)
        self.assertEqual(world.items["diamond"], 4)

    def test_side_tunnel_joins_primary_without_returning_to_surface_for_pickaxe_quota(self):
        tread = SHAFT[1]
        world, ex, state = fixture(start=(-1, tread[1], tread[2]))
        steps = drive(MineDiamond(count=3), ex, state, max_steps=800)
        moves = [tuple(map(floor, step["pos"])) for step in steps if step["op"] == "move_to"]
        self.assertEqual(moves[:2], [tread, BOTTOM])
        self.assertEqual(world.items["diamond"], 3)

    def test_seven_cell_dry_tunnel_rejoins_primary_tread(self):
        tread = SHAFT[1]
        lane = [(x, tread[1], tread[2]) for x in range(-7, 1)]
        world, ex, state = fixture(start=lane[0])
        for x, y, z in lane[:-1]:
            world.blocks[x, y, z] = world.blocks[x, y + 1, z] = "air"
        steps = drive(MineDiamond(count=3), ex, state, max_steps=800)
        moves = [tuple(map(floor, step["pos"])) for step in steps if step["op"] == "move_to"]
        self.assertEqual(moves[:len(lane)], [*lane[1:], BOTTOM])
        self.assertEqual(world.items["diamond"], 3)

    def test_deep_spine_promotes_six_new_cells_on_previously_failed_heading(self):
        world, ex, state = fixture(start=BOTTOM)
        del world.items["diamond"]
        shaft = [(0, y, z - 1) for _, y, z in SHAFT]
        spine = [shaft[-1], (1, Y, -1), (1, Y, 0), BOTTOM]
        for x, y, z in shaft + spine:
            for dy in (0, 1, 2):
                world.blocks[x, y + dy, z] = "air"
        memo = memo_for(state)
        memo.set_mine_shaft(shaft[0], lowest_pos=shaft[-1], heading=(-1, 0), route=shaft)
        self.assertTrue(memo.remember_diamond_spine(shaft[0], spine))

        # North and east already point into the saved spine. South cannot
        # extend forward, but its left rib can still dig six new cells west.
        for x, z in ((0, -2), (2, 0), (0, 1), (-7, 0)):
            world.blocks[x, Y - 1, z] = "water"
        ores = [(-4, Y + 1, z) for z in (1, 2, 3, 4)]
        world.exposures = {(-3, Y, 1): ores}
        world.blocks.update(dict.fromkeys(ores, "deepslate_diamond_ore"))
        first_face = (-1, Y + 1, 0)
        failures = 0
        dig = world.dig

        def unconfirmed(pos, **kwargs):
            nonlocal failures
            if tuple(pos) == first_face and failures < 2:
                # The initial cut and the bounded recovery both fail. Only
                # the later west rib can provide fresh evidence for that heading.
                failures += 1
                raise ApiError("dig_unconfirmed", "position out of sync")
            return dig(pos, **kwargs)

        with patch.object(world, "dig", side_effect=unconfirmed):
            steps = drive(MineDiamond(count=4), ex, state, max_steps=800)
        self.assertEqual(failures, 2)
        self.assertEqual([tuple(map(floor, step["pos"])) for step in steps
                          if step.get("reason") == "dig_position_resync"], [BOTTOM])
        west_treads = [(x, Y, 0) for x in range(-1, -7, -1)]
        self.assertEqual([tuple(step["pos"]) for step in steps
                          if step["op"] == "dig" and tuple(step["pos"]) in west_treads], west_treads)
        # A full three-cell interval is saved before the ore interrupts the next group.
        self.assertEqual([tuple(cell) for cell in memo.get_mine_shaft()["diamond_spine"]],
                         [*spine, *west_treads[:3]])
        self.assertEqual(world.items["diamond"], 4)

    def test_single_unconfirmed_spine_cut_recenters_then_continues(self):
        world, ex, state = fixture(start=BOTTOM)
        first_face = (0, Y + 1, -1)
        failed = False
        dig = world.dig

        def unconfirmed(pos, **kwargs):
            nonlocal failed
            if tuple(pos) == first_face and not failed:
                failed = True
                raise ApiError("dig_unconfirmed", "position out of sync")
            return dig(pos, **kwargs)

        with patch.object(world, "dig", side_effect=unconfirmed):
            steps = drive(MineDiamond(count=4), ex, state, max_steps=800)
        attempt = next(i for i, step in enumerate(steps)
                       if tuple(step.get("pos", ())) == first_face and step.get("error_code") == "dig_unconfirmed")
        first, recovered = steps[attempt + 1:attempt + 3]
        self.assertEqual((first["reason"], tuple(map(floor, first["pos"]))), ("dig_position_resync", BOTTOM))
        self.assertEqual((recovered["op"], tuple(recovered["pos"]), recovered["result"]["dug"]),
                         ("dig", first_face, "deepslate"))
        self.assertEqual(world.items["diamond"], 4)

    def test_each_new_deep_ore_renews_deadline(self):
        world, ex, state = fixture(start=BOTTOM)
        world.exposures[(1, Y, -9)] = ORES[:1]
        elapsed = 0
        dig = world.dig

        def slow_ore(pos, **kwargs):
            nonlocal elapsed
            result = dig(pos, **kwargs)
            if tuple(pos) in ORES:
                elapsed += 230
                index = ORES.index(tuple(pos))
                world.exposed.extend(ORES[index + 1:index + 2])
            return result

        with (patch.object(world, "dig", side_effect=slow_ore),
              patch("mcagent.skills.diamond.monotonic", side_effect=lambda: elapsed)):
            drive(MineDiamond(count=4), ex, state, max_steps=800)
        self.assertEqual(world.items["diamond"], 4)

    def test_worn_pick_pauses_and_reenters_same_shaft_after_checkpoint_reload(self):
        for reenter in (True, False):
            with self.subTest(reenter=reenter):
                world, ex, state = fixture(start=BOTTOM, wear=90)
                with self.assertRaisesRegex(MiningToolUnavailable, "补镐|耐久"):
                    drive(MineDiamond(count=4), ex, state, max_steps=800)
                self.assertEqual(world.items["diamond"], 1)
                interrupted = tuple(map(floor, world.st["pos"]))
                self.assertGreater(abs(interrupted[0]), 1)
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "memo.json"
                    memo_for(state).save_checkpoint(path)
                    world.picks[IRON] = 250
                    world.items[IRON] = 2
                    world.spare_iron = [250]
                    if reenter:
                        world.st["pos"] = [0.5, SHAFT[0][1], SHAFT[0][2] + .5]
                    ex, state = world.session()
                    self.assertTrue(memo_for(state).load_checkpoint(path))
                    steps = drive(MineDiamond(count=4), ex, state, max_steps=800)
                moves = [tuple(map(floor, step["pos"])) for step in steps if step["op"] == "move_to"]
                if reenter:
                    self.assertEqual(moves[:5], [BOTTOM, (0, Y, -1), (0, Y, -2), (0, Y, -3), (-1, Y, -3)])
                else:
                    x, _, z = interrupted
                    self.assertEqual(moves[0], (x + (-1 if x > 0 else 1), Y, z))
                self.assertEqual(memo_for(state).get_mine_shaft()["lowest_pos"], list(BOTTOM))
                self.assertEqual(world.items["diamond"], 4)

    def test_underground_exploration_continues_current_gear_quota(self):
        _, _, state = fixture(start=SHAFT[1])
        planner = RulePlanner(min_verified="offline")
        decision = planner._choose_explore_fallback(state, scout_radius=32, scout_reason="探索")
        self.assertEqual((decision.skill.name, decision.skill.args), ("mine_diamond", {"count": 4}))
