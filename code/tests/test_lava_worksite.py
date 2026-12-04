import unittest

from mcagent.skills.iron_lava import FillLavaBucket, survey_lava_stance, try_fill_mine_lava
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_iron_lava import ExpeditionWorld


class LavaWorksiteTests(unittest.TestCase):
    def test_roadside_source_needs_one_point_read_and_records_bank(self):
        start, source = (0, -54, 0), (2, -55, 0)
        world = ExpeditionWorld(start, source, rock=False)
        world.blocks[(2, -51, 0)] = 'stone'
        count = 0
        original = world.get_block

        def read(pos):
            nonlocal count
            count += tuple(pos) == source
            return original(pos)

        world.get_block = read
        ex, state = world.session()
        memo = memo_for(state)
        memo.observe_lava(source, {'name': 'lava'})
        survey_lava_stance(ex, state, state.st)
        survey_lava_stance(ex, state, state.st)
        pool, = memo.lava_pools()
        self.assertEqual((pool.status, pool.stance, pool.source_count), ('confirmed', start, 1))
        self.assertEqual(count, 1)

    def test_creates_a_supported_bank_before_moving_and_scooping(self):
        start, source = (0, 64, 0), (4, 64, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.blocks[(1, 62, 0)] = 'stone'
        world.find_blocks = lambda **_: {'blocks': [{'name': 'lava', 'pos': list(source), 'properties': {'level': 0}}]}
        # ExpeditionWorld normally expects a natural rock floor; accept the built tread too.
        world.move_to = lambda *a, **kw: GridWorld.move_to(world, *a, **kw)
        ex, state = world.session()
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ['place', 'move_to', 'interact'])
        self.assertEqual(world.blocks[(1, 63, 0)], 'cobblestone')
        self.assertEqual(state.count('lava_bucket'), 1)
        pool, = memo_for(state).lava_pools(include_unavailable=True)
        self.assertEqual((pool.stance, pool.successes, pool.status), ((1, 64, 0), 1, 'depleted'))

    def test_verified_bank_supplies_bucket_without_wide_scan(self):
        start, source, used = (0, 64, 0), (2, 64, 0), (3, 64, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.st["health"] = 8
        world.find_blocks = lambda **_: self.fail("已经核验的池和站位足够装桶")
        ex, state = world.session()
        memo = memo_for(state)
        for p in (source, used):
            memo.observe_lava(p, {"name": "lava", "properties": {"level": 0}}, fresh=True)
        memo.record_lava_stance(source, start, route_kind="surface", sky=True)
        memo.record_lava_success(used)
        drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(world.calls[-1][1]["pos"], list(source))
        pool, = memo.lava_pools(include_unavailable=True)
        self.assertEqual((pool.successes, pool.status), (2, "depleted"))

    def test_refills_dam_stock_and_plugs_flow_before_using_bucket(self):
        start, source, flow = (0, -54, 0), (2, -54, 0), (1, -54, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1, cobblestone=0, iron_pickaxe=1)
        rocks = [(x, y, z) for y in (0, 1, 2) for x in (-3, -2, -1, 0)
                 for z in (-2, -1, 0) if (x, y, z) not in ((0, 0, 0), (0, 1, 0))]
        # These exposed dry rocks are behind the player, away from the source.
        rocks = [(x, start[1] + dy, z) for x, dy, z in rocks]
        world.blocks.update({p: 'stone' for p in rocks})
        world.blocks.update({flow: 'lava', (1, -55, 0): 'stone'})
        original = world.get_block
        world.get_block = lambda pos: ({'name': 'lava', 'properties': {'level': 2}}
                                       if tuple(pos) == flow and world.blocks[flow] == 'lava' else original(pos))
        rocks.sort(key=lambda p: sum((p[i] - start[i]) ** 2 for i in range(3)))
        world.find_blocks = lambda **_: {'blocks': [{'name': 'stone', 'pos': list(p)} for p in rocks]}
        ex, state = world.session()
        drive(try_fill_mine_lava(ex, state, state.st, sources=(source,)), ex)
        self.assertEqual(ex.acts, ['dig'] * 16 + ['place', 'interact'])
        self.assertEqual(state.count('lava_bucket'), 1)
