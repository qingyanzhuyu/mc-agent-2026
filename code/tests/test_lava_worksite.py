import unittest

from mcagent.runtime import Replan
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

    def test_braces_diagonal_high_bank_and_dams_flow_before_entering(self):
        start, source = (0, 64, 0), (4, 63, 1)
        stance, floor, flow = (1, 64, 0), (1, 63, 0), (1, 64, 1)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.blocks.update({flow: "lava", (1, 63, 1): "stone"})
        original = world.get_block
        world.get_block = lambda pos: ({**original(pos), "properties": {"level": 2}}
                                       if tuple(pos) == flow and world.blocks[flow] == "lava" else original(pos))
        world.find_blocks = lambda **_: {"blocks": [{**original(source), "pos": source}]}
        world.move_to = lambda *a, **kw: GridWorld.move_to(world, *a, **kw)
        ex, state = world.session()

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(ex.acts, ["place", "place", "move_to", "interact"])
        self.assertEqual({tuple(req["pos"]) for op, req in world.calls if op == "place"}, {floor, flow})
        self.assertEqual(tuple(map(int, state.st["pos"])), stance)
        self.assertEqual(world.blocks[0, 63, 0], "stone")

    def test_steps_out_of_water_then_fills_from_dry_bank(self):
        start, source = (0, 64, 0), (3, 64, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.blocks[start] = "water"
        world.st.update(in_water=True, submerged=False, on_ground=False)
        world.open_stance((1, 64, 0))
        world.open_stance((0, 64, 2))
        world.find_blocks = lambda **_: {"blocks": [{**world.get_block(source), "pos": source}]}
        move = world.move_to

        def leave_water(*args, **kwargs):
            self.assertEqual(kwargs["pos"], [1.5, 64, 0.5])
            receipt = move(*args, **kwargs)
            world.st.update(in_water=False, on_ground=True)
            return receipt

        world.move_to = leave_water
        ex, state = world.session()

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(ex.acts, ["move_to", "interact"])
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_finishes_a_dry_landing_before_scooping(self):
        start, source = (0, 64, 0), (2, 64, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.find_blocks = lambda **_: {"blocks": [{**world.get_block(source), "pos": source}]}
        ex, state = world.session()
        read_status = world.status
        remaining_airborne = 2

        def landing_status(*args, **kwargs):
            nonlocal remaining_airborne
            if remaining_airborne:
                remaining_airborne -= 1
                return {**read_status(*args, **kwargs), "pos": [0.5, 65.2, 0.5], "on_ground": False}
            return read_status(*args, **kwargs)

        world.status = landing_status

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(tuple(world.calls[-1][1]["pos"]), source)
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_fills_an_upstream_source_missing_from_both_scans(self):
        start, source, flow = (0, 64, 0), (0, 64, 2), (1, 64, 2)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.blocks.update({flow: "lava", (1, 63, 2): "stone"})
        original = world.get_block
        world.get_block = lambda pos: ({**original(pos), "properties": {"level": 2}}
                                       if tuple(pos) == flow and world.blocks[flow] == "lava" else original(pos))
        world.find_blocks = lambda *, properties, **_: {
            "blocks": [] if properties else [{**world.get_block(flow), "pos": flow}],
        }
        ex, state = world.session()

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(ex.acts, ["place", "interact"])
        self.assertEqual(tuple(world.calls[-1][1]["pos"]), source)
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_does_not_cross_a_wet_lane_with_lava_underfoot(self):
        start, source = (0, 64, 0), (4, 64, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.st.update(in_water=True, on_ground=False)
        world.open_stance((2, 64, 0))
        world.blocks.update({start: "water", (1, 64, 0): "water", (1, 63, 0): "lava"})
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "未确认干岸"):
            drive(FillLavaBucket(), ex, state)

        self.assertEqual(ex.acts, [])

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

    def test_scoops_nearby_unverified_pool_before_departing_for_a_known_bank(self):
        start, source = (0, 64, 0), (0, 64, 3)
        far_bank, far_source = (48, 64, 0), (50, 64, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        for x, z in ((-1, 0), (1, 0), (0, -1)):
            world.blocks[x, 64, z] = world.blocks[x, 65, z] = "bedrock"
        world.blocks[0, 61, 1] = "stone"
        world.open_stance(far_bank)
        world.blocks[far_source] = "lava"
        ex, state = world.session()
        memo = memo_for(state)
        for cell in (source, far_source):
            memo.observe_lava(cell, {"name": "lava", "properties": {"level": 0}}, fresh=True)
        memo.record_lava_stance(far_source, far_bank, route_kind="surface", sky=True)

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(world.calls[-1][1]["pos"], list(source))
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_repairs_bank_from_memo_source_outside_standing_reach(self):
        start, source = (0, 64, 0), (4, 63, 0)
        world = ExpeditionWorld(start, source, rock=False, bucket=1)
        world.move_to = lambda *a, **kw: GridWorld.move_to(world, *a, **kw)
        ex, state = world.session()
        memo_for(state).observe_lava(source, {"name": "lava", "properties": {"level": 0}}, fresh=True)

        drive(FillLavaBucket(), ex, state)

        self.assertEqual(ex.acts, ["place", "move_to", "interact"])
        self.assertEqual(world.calls[-1][1]["pos"], list(source))
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_surface_landmark_above_buried_source_switches_to_staircase(self):
        start, source = (0, 94, 0), (5, 57, 0)
        world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
        for x in range(6):
            world.open_stance((x, 94, 0), headroom=6)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", source)
        memo.observe_lava(source, world.get_block(source))
        memo.set_mine_shaft((24, 94, 0), lowest_pos=(25, 93, 0), route=[(24, 94, 0), (25, 93, 0)])

        drive(FillLavaBucket(), ex, state, max_steps=500)

        self.assertLess(next(req["pos"][0] for op, req in world.calls if op == "dig"), 10)
        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"], [source])
        self.assertIs(memo.lava_pools(include_unavailable=True)[0].sky, False)

    def test_remembered_covered_high_source_can_resume_without_surface_landmark(self):
        start, source = (0, 78, 0), (3, 57, 0)
        world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
        ex, state = world.session()
        memo_for(state).observe_lava(source, world.get_block(source), fresh=True, sky=False)

        drive(FillLavaBucket(), ex, state, max_steps=300)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual([tuple(req["pos"]) for op, req in world.calls if op == "interact"], [source])

    def test_surface_hint_without_confirmed_roof_does_not_trigger_excavation(self):
        start, source = (0, 94, 0), (5, 57, 0)
        world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
        for x in range(6):
            world.open_stance((x, 94, 0), headroom=6)
        world.blocks[5, 61, 0] = "occluded"
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", source)
        memo.observe_lava(source, world.get_block(source))

        with self.assertRaisesRegex(Replan, "未确认岩浆源格"):
            drive(FillLavaBucket(), ex, state)

        self.assertNotIn("dig", ex.acts)
        self.assertNotIn("interact", ex.acts)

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
