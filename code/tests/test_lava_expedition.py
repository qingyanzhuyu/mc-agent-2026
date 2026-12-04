import unittest

from mcagent.runtime import EnvBlocked
from mcagent.skills.iron_lava import FillLavaBucket
from mcagent.skills.lava_expedition import visit_memo_lava
from mcagent.skills.mine_return import recorded_mine_waypoints
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_iron_lava import ExpeditionWorld


class BankWorld(ExpeditionWorld):
    def __init__(self, y=-20, *, uses=250, cobblestone=16):
        super().__init__((0, y, 0), (12, -20, 0), bucket=1, iron_pickaxe=1, cobblestone=cobblestone)
        self.uses = uses
        self.flows = set()

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for stack in inv['items']:
            if stack['name'] == 'iron_pickaxe':
                stack['durability'] = [self.uses, 250]
        return inv

    def get_block(self, pos):
        block = super().get_block(pos)
        if tuple(pos) in self.flows and block['name'] in ('lava', 'water'):
            block['properties']['level'] = 3
        return block

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.uses -= 1
        return super().dig(pos, collect, tool=tool, stop_on=stop_on)

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        x, y, z = block_cell(self.st['pos'])
        sx, sy, sz = pos
        assert abs(x - sx) + abs(z - sz) == 1 and y >= sy, (x, y, z, pos)
        return super().interact(pos, entity_id, item, stop_on=stop_on)

    def start_expedition(self):
        ex, state = self.session()
        memo_for(state).record_seen('lava', 'lava', self.source)
        return ex, state


class MemoLavaBankTests(unittest.TestCase):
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

    def test_durability_covers_new_return_treads_not_a_fixed_large_reserve(self):
        for uses, succeeds in ((44, True), (43, False)):
            with self.subTest(uses=uses):
                world = BankWorld(y=-19, uses=uses, cobblestone=2)
                ex, state = world.start_expedition()
                if succeeds:
                    drive(FillLavaBucket(), ex, state, max_steps=200)
                    self.assertEqual(state.count('lava_bucket'), 1)
                    self.assertEqual(world.uses, 22)
                else:
                    for _ in range(2):  # Retrying at the tunnel tail cannot forget the return budget.
                        with self.assertRaisesRegex(EnvBlocked, '封口材料和出口镐耐久'):
                            drive(visit_memo_lava(ex, state, lambda _: self.fail('未抵达安全岸边')), ex, max_steps=200)
                    self.assertEqual(world.uses, 23)
                    self.assertEqual(block_cell(state.pos), (10, -19, 0))
