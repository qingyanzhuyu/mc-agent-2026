"""C-1259: two-cell diamond ribs, exposed faces, and guarded side work."""
import unittest

from mcagent.client import Client, Config
from mcagent.runtime import State
from mcagent.skills.base import rec
from mcagent.skills.diamond_branch import DIAMOND_RIB_SPACING
from mcagent.skills.mine_shaft import DIAMOND_LAYER_Y, branch_mine_level
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import CountingExecutor, GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_terrain_view import _Gateway


Y = DIAMOND_LAYER_Y
DIAMOND = "deepslate_diamond_ore"
COAL = "deepslate_coal_ore"


class FishboneRock(GridWorld):
    def __init__(self, changes):
        blocks = {(x, y, z): "deepslate" for x in range(-3, 8) for y in range(Y - 2, Y + 4)
                  for z in range(-4, 5)}
        blocks.update({(0, Y, 0): "air", (0, Y + 1, 0): "air"})
        blocks.update(changes)
        super().__init__(pos=(0.5, Y, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        self.st["dimension"] = "overworld"

    def find_blocks(self, **_):
        raise AssertionError("diamond fishbone must not do a radius find")


class DiamondFishboneTests(unittest.TestCase):
    def run_branch(self, ex, state, **kwargs):
        hits = []

        def branch():
            hits.extend((yield from branch_mine_level(
                ex, state, level_y=Y, target_ores=(DIAMOND,), bonus_ores=(COAL,), max_length=1,
                heading_override=(1, 0), track_primary_shaft=False, local_faces_only=True,
                rib_spacing=DIAMOND_RIB_SPACING, **kwargs,
            )))

        drive(branch(), ex)
        return hits

    def test_parallel_ribs_are_two_cells_apart_without_radius_discovery(self):
        far = (3, Y + 1, 3)
        world = FishboneRock({far: DIAMOND})
        ex, state = world.session()
        landings = []
        hits = self.run_branch(ex, state, collect_bonus=False, rib_groups=2,
                               on_landing=lambda _, cell: landings.append(cell))

        self.assertEqual(hits, [])
        self.assertEqual(landings, [(0, Y, 1), (0, Y, -1), (1, Y, 0), (2, Y, 0),
                                    (2, Y, 1), (2, Y, -1), (3, Y, 0), (4, Y, 0)])
        self.assertEqual(memo_for(state).query("diamond_ore", dimension="overworld"), [])

    def test_first_cut_reveals_a_side_target_and_records_it_before_further_mining(self):
        ore = (1, Y + 1, 1)
        world = FishboneRock({ore: DIAMOND})
        ex, state = world.session()

        self.assertEqual(self.run_branch(ex, state, collect_bonus=False), [list(ore)])
        self.assertEqual(block_cell(world.st["pos"]), (0, Y, 1))
        self.assertEqual(world.blocks[ore], DIAMOND)
        self.assertIn(ore, [entry.pos for entry in memo_for(state).query("diamond_ore", dimension="overworld")])

    def test_named_section_face_is_found_without_probing_a_masked_face(self):
        gateway = _Gateway()
        gateway.position = [5.5, Y, 5.5]
        gateway.motion["on_ground"] = True
        visible, masked = (4, Y + 1, 5), (6, Y + 1, 5)
        gateway.blocks.update({visible: DIAMOND, masked: DIAMOND})
        gateway.section_names[masked] = "occluded"
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        state = State()
        state.set_status(client.status())
        ex = CountingExecutor(client, state)

        self.assertEqual(self.run_branch(ex, state, collect_bonus=False), [list(visible)])
        self.assertTrue(gateway.sections)
        self.assertFalse(gateway.reads)

    def test_side_cut_rescans_newly_exposed_target_before_next_bonus(self):
        first, next_bonus, ore = (-1, Y + 1, 0), (1, Y + 1, 0), (-2, Y + 1, 0)
        world = FishboneRock({first: COAL, next_bonus: COAL, ore: DIAMOND})
        ex, state = world.session()

        def sweep(_origin, _protected, blocks, *, dig_guard):
            self.assertEqual(len(blocks), 1)
            row = blocks[0]
            if dig_guard(row["pos"], row["name"]):
                receipt = ex.dig(list(row["pos"]), collect=True)
                yield rec("dig", receipt, pos=list(row["pos"]), item=row["name"])

        self.assertEqual(self.run_branch(ex, state, side_sweep=sweep), [list(ore)])
        self.assertNotIn(first, world.blocks)
        self.assertEqual(world.blocks[next_bonus], COAL)

    def test_side_cut_rechecks_natural_air_and_fluid_after_observation(self):
        bonus, neighbor = (-1, Y + 1, 0), (-2, Y + 1, 0)
        for name in ("air", "cave_air", "water", "lava"):
            with self.subTest(name=name):
                world = FishboneRock({bonus: COAL})
                ex, state = world.session()
                verdicts = []

                def sweep(_origin, _protected, blocks, *, dig_guard):
                    row = blocks[0]
                    world.blocks[neighbor] = name
                    verdicts.append(dig_guard(row["pos"], row["name"]))
                    yield from ()

                self.assertEqual(self.run_branch(ex, state, side_sweep=sweep), [])
                self.assertTrue(verdicts)
                self.assertFalse(any(verdicts))
                self.assertEqual(world.blocks[bonus], COAL)
