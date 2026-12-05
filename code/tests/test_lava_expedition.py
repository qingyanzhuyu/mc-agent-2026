import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron_lava import FillLavaBucket, _fill_expedition, _rescan_landmark
from mcagent.skills.landmark_nav import LandmarkRouteBlocked
from mcagent.skills.lava_expedition import visit_memo_lava
from mcagent.skills.mine_return import record_mine_trail, recorded_mine_waypoints
from mcagent.skills.mine_shaft import horizontal_step
from mcagent.skills.mining import MineStepUnsafe
from mcagent.skills.sightline import DIG_EYE_REACH, block_cell, eye_to_block_dist
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_iron_lava import ExpeditionWorld


class BankWorld(ExpeditionWorld):
    def __init__(self, y=-20, *, uses=250, cobblestone=16, start_x=0, source_x=12, stone_uses=0):
        super().__init__((start_x, y, 0), (source_x, -20, 0), bucket=1, iron_pickaxe=1,
                         cobblestone=cobblestone, stone_pickaxe=int(stone_uses > 0))
        self.uses = uses
        self.stone_uses = stone_uses
        self.flows = set()

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for stack in inv['items']:
            if stack['name'] == 'iron_pickaxe':
                stack['durability'] = [self.uses, 250]
            elif stack['name'] == 'stone_pickaxe':
                stack['durability'] = [self.stone_uses, 131]
        return inv

    def get_block(self, pos):
        block = super().get_block(pos)
        if tuple(pos) in self.flows and block['name'] in ('lava', 'water'):
            block['properties']['level'] = 3
        return block

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool == 'stone_pickaxe':
            self.stone_uses -= 1
        else:
            self.uses -= 1
        return super().dig(pos, collect, tool=tool, stop_on=stop_on)

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        assert eye_to_block_dist(self.st, pos) <= DIG_EYE_REACH, (self.st['pos'], pos)
        return super().interact(pos, entity_id, item, stop_on=stop_on)

    def start_expedition(self):
        ex, state = self.session()
        memo_for(state).record_seen('lava', 'lava', self.source)
        return ex, state


class MemoLavaBankTests(unittest.TestCase):
    def test_waits_for_dry_landing_at_the_shaft_mouth_before_descending(self):
        start = (0, 50, 0)
        shaft = [(8 + i, 47 - i, 0) for i in range(5)]
        source = (17, 42, 0)

        class DelayedLandingWorld(ExpeditionWorld):
            landing_reads = 0

            def move_to(self, *args, pos, rng=1, **kwargs):
                result = super().move_to(*args, pos=pos, rng=rng, **kwargs)
                if block_cell(pos) == shaft[0] and rng == 1:
                    self.st["pos"][1] += 0.9
                    self.st["on_ground"] = False
                    self.landing_reads = 3
                    result["pos"] = self.st["pos"].copy()
                return result

            def status(self, timeout=10):
                if self.landing_reads:
                    self.landing_reads -= 1
                    if not self.landing_reads:
                        self.st.update(pos=[8.5, 47, 0.5], on_ground=not self.wet, in_water=self.wet)
                return super().status(timeout)

        for wet in (False, True):
            with self.subTest(wet=wet):
                world = DelayedLandingWorld(start, source, bucket=1, iron_pickaxe=1)
                world.wet = wet
                world.open_stance(start, headroom=21)
                for tread in shaft:
                    world.open_stance(tread, headroom=3)
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_mine_shaft(shaft[0], lowest_pos=shaft[-1], route=shaft)
                memo.record_seen("lava_source", "lava", source)
                if wet:
                    with self.assertRaises(Replan):
                        drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(ex.acts, ["move_to"])
                    self.assertFalse(memo.lava_cooling(source))
                else:
                    drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertIn(shaft[-1], [block_cell(q["pos"]) for op, q in world.calls if op == "move_to"])

    def test_replaces_a_worn_pick_before_spending_the_exit_reserve(self):
        class RefitWorld(BankWorld):
            passive_dig_drops = frozenset({"crafting_table"})

            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                if self.get_block(pos)["name"] == "crafting_table":
                    return ExpeditionWorld.dig(self, pos, collect, tool=tool, stop_on=stop_on)
                return super().dig(pos, collect, tool=tool, stop_on=stop_on)

            def craft(self, item, count=1, **kwargs):
                self.calls.append(("craft", {"item": item, "count": count}))
                assert count == 1
                if item == "crafting_table":
                    self.items["oak_planks"] -= 4
                    self.items[item] = 1
                else:
                    assert item == "stone_pickaxe" and "crafting_table" in self.blocks.values()
                    self.items[item] = 1
                    self.items["cobblestone"] -= 3
                    self.items["stick"] -= 2
                    self.stone_uses = 131
                return {"crafted": item, "gained": 1}

        for cobblestone, succeeds in ((16, True), (4, False)):
            with self.subTest(cobblestone=cobblestone):
                world = RefitWorld(y=-19, uses=5, source_x=4, cobblestone=cobblestone)
                world.items.update(stick=2, oak_planks=4)
                world.open_stance((-1, -19, 0), headroom=3)
                world.open_stance((2, -19, 0), headroom=3)
                ex, state = world.start_expedition()
                if succeeds:
                    drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    self.assertEqual(world.uses, 5)
                    self.assertEqual([q["item"] for op, q in world.calls if op == "craft"],
                                     ["crafting_table", "stone_pickaxe"])
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertNotIn("crafting_table", world.blocks.values())
                else:
                    with self.assertRaisesRegex(EnvBlocked, "封口材料和出口镐耐久"):
                        drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(ex.acts, [])

    def test_bucket_cools_only_the_blocked_source_and_cuts_to_its_pool_neighbor(self):
        world = BankWorld(source_x=2)
        start, blocked = (0, -20, 0), (0, -21, 1)
        world.blocks[blocked] = 'lava'
        # The +X tread is the only cut available. The real pool neighbor in its
        # shell makes it unsafe for the first lead, but legal for the second.
        for cell in ((0, -18, 0), (-1, -20, 0), (0, -20, -1), (0, -20, 1)):
            world.blocks[cell] = 'bedrock'
        ex, state = world.session()
        memo = memo_for(state)
        for source in (blocked, world.source):
            memo.record_seen('lava_source', 'lava', source)
        self.assertEqual([set(pool.sources) for pool in memo.lava_pools()], [{blocked, world.source}])
        # The route miss must not become a third pool-wide failure.
        for _ in range(2):
            memo.record_lava_failure(blocked)

        with patch('mcagent.skills.lava_expedition.card_hit') as marker:
            drive(_fill_expedition(ex, state), ex)

        self.assertTrue(memo.lava_cooling(blocked))
        self.assertFalse(memo.lava_cooling(world.source))
        pool, = memo.lava_pools()
        self.assertEqual((pool.status, pool.sources, pool.successes), ('good', (blocked,), 1))
        self.assertEqual((state.count('bucket'), state.count('lava_bucket')), (0, 1))
        self.assertEqual([tuple(q['pos']) for op, q in world.calls if op == 'interact'], [world.source])
        self.assertEqual({tuple(q['pos']) for op, q in world.calls if op == 'dig'},
                         {(1, -20, 0), (1, -19, 0)})
        self.assertEqual(world.get_block(blocked)['name'], 'lava')
        self.assertIn((start, (1, -20, 0)), [tuple(map(block_cell, p)) for p in recorded_mine_waypoints(state)])
        self.assertEqual(sum(call.args[0] == 'C-1304' for call in marker.call_args_list), 2)
        self.assertEqual(drive(visit_memo_lava(ex, state, lambda _: self.fail('源格仍在冷却'), bucket=True), ex), [])

    def test_only_bucket_hands_off_from_a_bank_beyond_casting_reach(self):
        for bucket in (True, False):
            with self.subTest(bucket=bucket):
                world = BankWorld(y=-18, source_x=3)
                for stance in ((-1, -18, 0), (1, -18, 0), (2, -19, 0)):
                    world.open_stance(stance)
                ex, state = world.start_expedition()
                self.assertGreater(eye_to_block_dist(state.st, world.source), 3.75)

                if bucket:
                    drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(state.count('lava_bucket'), 1)
                    self.assertEqual(block_cell(state.pos), (0, -18, 0))
                    self.assertNotIn('move_to', ex.acts)
                else:
                    def work(source):
                        self.assertEqual(source, world.source)
                        self.assertLessEqual(eye_to_block_dist(state.st, source), 3.75)
                        yield from ()
                        return True

                    drive(visit_memo_lava(ex, state, work), ex)
                    self.assertEqual(block_cell(state.pos), (1, -18, 0))

                self.assertNotIn('dig', ex.acts)

    def test_bucket_does_not_cool_a_lead_when_excavation_is_interrupted(self):
        world = BankWorld()
        other = (13, -20, 0)
        world.blocks[other] = 'lava'
        ex, state = world.start_expedition()
        memo = memo_for(state)
        memo.record_seen('lava_source', 'lava', world.source)
        memo.record_seen('lava_source', 'lava', other)
        dig = world.dig

        def hurt_during_dig(*args, **kwargs):
            receipt = dig(*args, **kwargs)
            world.st['health'] -= 1
            return receipt

        with patch.object(world, 'dig', side_effect=hurt_during_dig), self.assertRaises(Replan):
            drive(_fill_expedition(ex, state), ex)

        self.assertEqual(ex.acts.count('dig'), 1)
        self.assertNotIn('interact', ex.acts)
        self.assertFalse(memo.lava_cooling(world.source))
        self.assertFalse(memo.lava_cooling(other))

    def test_sand_shore_moves_to_firm_ground_before_excavating_for_lava(self):
        start, source = (0, 45, 0), (4, 42, 0)
        world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
        for y in range(45, 66):
            world.blocks[(0, y, 0)] = "air"
        world.blocks[(0, 44, 0)] = "sand"
        world.open_stance((1, 45, 0), headroom=3)
        ex, state = world.session()
        memo_for(state).record_seen("lava_source", "lava", source)

        drive(_fill_expedition(ex, state), ex)

        moves = [block_cell(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves[0], (1, 45, 0))
        self.assertIn("dig", ex.acts)
        self.assertEqual(world.blocks[(0, 44, 0)], "sand")
        self.assertEqual(state.count("lava_bucket"), 1)

    def test_sand_shore_without_firm_neighbor_does_not_cool_the_source(self):
        start, source = (0, 45, 0), (4, 42, 0)
        world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
        for y in range(45, 66):
            world.blocks[(0, y, 0)] = "air"
        world.blocks[(0, 44, 0)] = "sand"
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_seen("lava_source", "lava", source)

        with self.assertRaises(EnvBlocked) as blocked:
            drive(_fill_expedition(ex, state), ex)

        self.assertEqual(blocked.exception.missing_predicate, "lava_dry_shore")
        self.assertFalse(memo.lava_cooling(source))
        self.assertFalse(ex.acts)

    def test_pumpkin_departure_reanchors_or_preserves_the_lava_lead(self):
        start, source = (0, 45, 0), (4, 42, 0)
        bank = (1, 44, 0)
        for headroom in (3, 2, 0):
            with self.subTest(headroom=headroom):
                world = ExpeditionWorld(start, source, bucket=1, iron_pickaxe=1)
                world.open_stance(start, headroom=21)
                world.blocks[(0, 44, 0)] = "pumpkin"
                if headroom:
                    world.open_stance(bank, headroom=headroom)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_seen("lava_source", "lava", source)

                if headroom == 3:
                    drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(state.count("lava_bucket"), 1)
                    moves = (block_cell(args["pos"]) for op, args in world.calls if op == "move_to")
                    self.assertEqual(next(moves), bank)
                    self.assertEqual(world.blocks[(0, 44, 0)], "pumpkin")
                else:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(_fill_expedition(ex, state), ex)
                    self.assertEqual(blocked.exception.missing_predicate, "lava_dry_shore")
                    self.assertEqual(ex.acts, [])
                self.assertFalse(memo.lava_cooling(source))

    def test_cuts_twelve_block_same_level_approach_without_opening_lava_at_feet(self):
        world = BankWorld()
        ex, state = world.start_expedition()
        drive(FillLavaBucket(), ex, state, max_steps=200)
        self.assertEqual(state.count('lava_bucket'), 1)
        digs = {tuple(q['pos']) for op, q in world.calls if op == 'dig'}
        self.assertTrue({(1, -20, 0), (1, -19, 0)} <= digs)
        self.assertNotIn(world.source, digs)
        self.assertEqual(world.get_block((11, -20, 0))['name'], 'stone')
        paths = [tuple(map(block_cell, p)) for p in recorded_mine_waypoints(state)]
        self.assertTrue(any(p[0] == (0, -20, 0) and p[-1] == block_cell(state.pos) for p in paths))

    def test_same_level_tunnel_opens_next_to_only_the_target_source(self):
        world = BankWorld(source_x=2)
        world.blocks[0, -18, 0] = 'bedrock'  # No upward cut; the last tread must be level.
        ex, state = world.start_expedition()
        drive(_fill_expedition(ex, state), ex)

        self.assertEqual(state.count('lava_bucket'), 1)
        self.assertEqual(block_cell(state.pos), (1, -20, 0))
        self.assertEqual({tuple(q['pos']) for op, q in world.calls if op == 'dig'},
                         {(1, -20, 0), (1, -19, 0)})
        self.assertNotIn('place', ex.acts)

    def test_horizontal_step_still_rejects_other_liquids_and_a_source_in_the_tread(self):
        landing, shell = (1, -20, 0), (2, -20, 0)
        for name, cell, allowed, flowing in (
            ('lava', shell, (), False),
            ('lava', shell, (shell,), True),
            ('water', shell, (shell,), False),
            ('lava', landing, (landing,), False),
            ('lava', (1, -21, 0), ((1, -21, 0),), False),
        ):
            with self.subTest(name=name, cell=cell, allowed=allowed, flowing=flowing):
                world = BankWorld()
                world.open_stance(landing)
                world.blocks[cell] = name
                if flowing:
                    world.flows.add(cell)
                ex, state = world.session()
                with self.assertRaises(MineStepUnsafe):
                    drive(horizontal_step(ex, state, landing, avoid_caves=False, allowed_fluids=allowed), ex)
                self.assertEqual(block_cell(state.pos), (0, -20, 0))
                self.assertEqual(ex.acts, [])

    def test_work_bank_accepts_reachable_source_two_columns_away_without_moving(self):
        world = BankWorld(y=-19, source_x=2)
        for x in (-1, 1):
            world.open_stance((x, -19, 0))
        ex, state = world.start_expedition()
        drive(_fill_expedition(ex, state), ex)

        self.assertEqual(state.count('lava_bucket'), 1)
        self.assertEqual(block_cell(state.pos), (0, -19, 0))
        self.assertNotIn('dig', ex.acts)
        self.assertNotIn('move_to', ex.acts)

    def test_climbs_from_two_blocks_below_without_undercutting_the_source(self):
        world = BankWorld(y=-22)
        ex, state = world.start_expedition()
        drive(FillLavaBucket(), ex, state, max_steps=200)
        self.assertEqual(state.count('lava_bucket'), 1)
        self.assertEqual(world.get_block((11, -20, 0))['name'], 'stone')

    def test_seals_reachable_head_height_flow_before_entering_the_tunnel(self):
        for liquid in ('lava', 'water'):
            with self.subTest(liquid=liquid):
                world = BankWorld(y=-19, cobblestone=3)
                flow, landing = (2, -18, 0), (1, -19, 0)
                world.blocks[flow] = liquid
                world.flows.add(flow)
                world.blocks[1, -18, 0] = 'air'
                ex, state = world.start_expedition()
                drive(FillLavaBucket(), ex, state, max_steps=200)
                self.assertEqual(state.count('lava_bucket'), 1)
                plug = next(i for i, (op, q) in enumerate(world.calls) if op == 'place' and tuple(q['pos']) == flow)
                advance = next(i for i, (op, q) in enumerate(world.calls)
                               if op == 'move_to' and block_cell(q['pos']) == landing)
                self.assertLess(plug, advance)
                self.assertEqual(world.get_block(flow)['name'], 'cobblestone')
                self.assertEqual(state.count('cobblestone'), 2)

    def test_switches_to_cobbled_deepslate_when_first_plug_uses_the_last_cobblestone(self):
        world = BankWorld(y=-19, cobblestone=1)
        world.items['cobbled_deepslate'] = 3
        world.blocks[0, -18, -1] = world.blocks[1, -18, 0] = 'air'
        flows = {(1, -18, -1), (2, -18, 0)}
        world.blocks.update(dict.fromkeys(flows, 'lava'))
        world.flows.update(flows)
        ex, state = world.start_expedition()
        drive(FillLavaBucket(), ex, state, max_steps=200)
        self.assertEqual(state.count('lava_bucket'), 1)
        self.assertEqual({(tuple(q['pos']), q['item']) for op, q in world.calls if op == 'place'},
                         {((1, -18, -1), 'cobblestone'), ((2, -18, 0), 'cobbled_deepslate')})

    def test_deepslate_is_an_excavation_candidate_not_a_dead_end(self):
        world = BankWorld(y=-19)
        world.blocks[1, -19, 0] = world.blocks[1, -18, 0] = 'deepslate'
        ex, state = world.start_expedition()
        drive(FillLavaBucket(), ex, state, max_steps=200)
        self.assertEqual(state.count('lava_bucket'), 1)
        self.assertIn(('dig', {'pos': [1, -19, 0]}), world.calls)

    def test_only_reports_fluid_or_void_box_when_all_four_sides_are_hazardous(self):
        for obstacle, reason in (('void_air', '周围没有可逆、干燥的开凿落点'),
                                 ('bedrock', '通路未通过承重、流体、净空或回程复核')):
            with self.subTest(obstacle=obstacle):
                world = BankWorld(y=-19)
                for x, z in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                    world.blocks[x, -19, z] = obstacle
                ex, state = world.start_expedition()
                with self.assertRaisesRegex(EnvBlocked, reason):
                    drive(visit_memo_lava(ex, state, lambda _: self.fail('未抵达安全岸边')), ex)
                self.assertEqual(ex.acts, [])

    def test_resumed_sixty_tread_route_reserves_combined_wear_and_the_next_cuts(self):
        for iron, stone, succeeds in ((30, 30, True), (9, 8, True), (8, 8, False)):
            with self.subTest(iron=iron, stone=stone):
                world = BankWorld(y=-19, start_x=59, source_x=62, uses=iron, stone_uses=stone, cobblestone=2)
                route = [(x, -19, 0) for x in range(60)]
                for tread in route[:-1]:
                    world.open_stance(tread)
                # Once the next tread is cut, the source is in sight from two columns back.
                world.open_stance((61, -19, 0))
                ex, state = world.start_expedition()
                record_mine_trail(state, route, scope=state.world_scope(), extend=True, dry_descent=True, allow_level=True)
                task = _fill_expedition(ex, state)
                if succeeds:
                    drive(task, ex)
                    self.assertEqual(state.count('lava_bucket'), 1)
                    self.assertEqual(block_cell(state.pos), (60, -19, 0))
                    self.assertEqual(world.uses + world.stone_uses, iron + stone - 2)
                else:
                    with self.assertRaisesRegex(EnvBlocked, '封口材料和出口镐耐久'):
                        drive(task, ex)
                    self.assertEqual(ex.acts, [])


class LongBucketExpeditionTests(unittest.TestCase):
    @staticmethod
    def _world(**kwargs):
        world = BankWorld(**kwargs)
        world.items.update(stick=8, crafting_table=1)
        return world

    def test_long_bucket_trip_refits_stone_picks_repeatedly_and_keeps_iron_wear(self):
        world = self._world(y=-20, start_x=0, source_x=80, uses=40, stone_uses=10, cobblestone=64)
        crafts, tools = [], []
        dig = world.dig

        def tracked_dig(pos, collect=True, *, tool=None, stop_on=None):
            tools.append(tool)
            return dig(pos, collect, tool=tool, stop_on=stop_on)

        def craft_spare(ex, state, **_):
            crafts.append(state.count("cobblestone"))
            world.items["stone_pickaxe"] = 1
            world.stone_uses = 131
            world.items["cobblestone"] -= 3
            world.items["stick"] -= 2
            state.invalidate_inventory()
            if False:
                yield {}
            return True

        ex, state = world.start_expedition()
        with patch.object(world, "dig", side_effect=tracked_dig), patch(
                "mcagent.skills.lava_expedition.try_craft_spare_stone_pick", side_effect=craft_spare):
            drive(_fill_expedition(ex, state), ex, max_steps=800)

        self.assertEqual(state.count("lava_bucket"), 1)
        self.assertEqual(world.uses, 40)
        self.assertGreaterEqual(len(crafts), 2)
        self.assertEqual(set(tools), {"stone_pickaxe"})

    def test_long_bucket_trip_without_refit_materials_is_refused_before_digging(self):
        world = BankWorld(y=-20, start_x=0, source_x=60, uses=20, stone_uses=0, cobblestone=0)
        ex, state = world.start_expedition()
        with self.assertRaisesRegex(EnvBlocked, "出发前预算不足"):
            drive(_fill_expedition(ex, state), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.uses, 20)
        self.assertEqual(state.count("lava_bucket"), 0)

    def test_route_estimate_walks_a_recorded_descent_instead_of_cutting_it(self):
        from mcagent.skills.lava_expedition import _route_cut_estimate

        start, source = (0, 46, 0), (70, -60, 0)
        shaft = [(70, 46 - i, 0) for i in range(105)]
        self.assertEqual(_route_cut_estimate(start, source), 3 * (106 + 70))
        self.assertLessEqual(_route_cut_estimate(start, source, shaft), 3 * 2)

    def test_refit_capacity_counts_stone_sticks_and_the_reclaimed_table(self):
        from mcagent.skills.lava_expedition import _refit_capacity

        world = BankWorld(y=-20, stone_uses=0, cobblestone=9)
        world.items.update(stick=2, oak_planks=4)
        ex, state = world.start_expedition()
        self.assertEqual(_refit_capacity(state), 1)
        world.items["stick"] = 0
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        self.assertEqual(_refit_capacity(state), 0)


class FarLavaApproachTests(unittest.TestCase):
    def test_far_blocked_bank_route_tries_one_anchor_per_pool_without_cooling_the_rest(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        world.st.update(dimension="overworld", is_day=True, time_of_day=6000, on_ground=True)
        ex, state = world.session()
        memo = memo_for(state)
        pool = [(40 + x, 64, z) for x in range(5) for z in range(4)]
        for cell in pool:
            memo.observe_lava(cell, {"name": "lava", "properties": {"level": 0}},
                              dimension="overworld", fresh=True, sky=True)
        walks = []

        def blocked(*args, **kwargs):
            walks.append((args[3], kwargs))
            raise LandmarkRouteBlocked("surface_lava", reason="blocked approach")

        with patch("mcagent.skills.iron_lava.walk_to_landmark_anchor", side_effect=blocked):
            with self.assertRaises(LandmarkRouteBlocked):
                drive(_rescan_landmark(ex, state, state.st, block_cell(state.st["pos"]), set()), ex)

        self.assertEqual(len(walks), 1)
        representative, kwargs = walks[0]
        self.assertIs(kwargs["surface"], True)
        # Only the attempted representative is cooled; the other 19 source cells stay usable.
        self.assertEqual([cell for cell in pool
                          if memo.is_blocked(cell, dimension="overworld", category="landmark")],
                         [representative])

        # Walking around the pool must still allow a fresh attempt on another bank.
        world.st["pos"] = [56.5, 64.0, 20.5]
        state.set_status(world.status())
        with patch("mcagent.skills.iron_lava.walk_to_landmark_anchor", return_value=iter(())) as retry:
            task = _rescan_landmark(ex, state, state.st, block_cell(state.st["pos"]), set())
            with self.assertRaises(StopIteration) as finished:
                while True:
                    next(task)
            anchor = finished.exception.value
        self.assertEqual(retry.call_count, 1)
        self.assertIn(anchor, pool)
        self.assertNotEqual(anchor, representative)
