import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_shelter import seal_mine
from mcagent.skills.night_mine_materials import NightMineMaterials
from mcagent.skills.observations import observe_block
from mcagent.skills.testing import drive
from tests.test_underground_night import MineWorld


class MaterialsMine(MineWorld):
    PICK_MAX = {**MineWorld.PICK_MAX, 'diamond_pickaxe': 1561}

    def __init__(self, *, pick='diamond_pickaxe', **items):
        super().__init__(y=-40, pick=pick)
        self.items.update(items)
        self.levels = {}
        self.silk = None

    def get_block(self, pos):
        block = super().get_block(pos)
        if tuple(pos) in self.levels:
            block['properties'] = {'level': self.levels[tuple(pos)]}
        return block

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for stack in (*inv['items'], inv['held']):
            if stack and stack['name'] == self.silk:
                stack['enchantments'] = [{'name': 'silk_touch', 'level': 1}]
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        return self._reply('dig', dict(pos=list(pos), collect=collect, tool=tool, stop_on=stop_on))

    def add_liquid(self, pos, name='lava', level=0):
        self.blocks[pos] = name
        self.levels[pos] = level
        self.invalidate_block_cache(pos)


def scoop_lava(world, *, pos, item, **_):
    cell = tuple(pos)
    assert item == 'bucket' and world.blocks[cell] == 'lava' and world.levels[cell] == 0
    del world.blocks[cell], world.levels[cell]
    world.items['bucket'] -= 1
    world.items['lava_bucket'] = world.items.get('lava_bucket', 0) + 1
    return {'target': pos, 'changed': True}


def drop(item, expected_tool, *, deposit=True):
    def dig(world, *, pos, tool, collect, stop_on):
        assert not collect and stop_on == ('hurt', 'death') and tool == expected_tool
        name = world.blocks.pop(tuple(pos))
        if deposit:
            world.items[item] = world.items.get(item, 0) + 1
        return {'dug': name, 'gained': {item: 1}}
    return dig


class NightMineMaterialsTests(unittest.TestCase):
    def setUp(self):
        cooldown = patch.dict(_COOLDOWN, clear=True)
        cooldown.start()
        self.addCleanup(cooldown.stop)
        no_sleep = patch('mcagent.skills.night_mine_materials.sleep')
        no_sleep.start()
        self.addCleanup(no_sleep.stop)

    def seal(self, world):
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)
        info = state.get_sealed_shelter()
        self.assertTrue(state.is_in_sealed_shelter())
        world.calls.clear()
        ex.acts.clear()
        return ex, state, info

    def assert_unchanged_route(self, world, state, info):
        self.assertEqual(state.get_sealed_shelter()['exit_plan'], info['exit_plan'])
        for cell in info['exit_plan']['seal_cells']:
            self.assertEqual(world.blocks[cell], 'cobblestone')
        for x, y, z in info['mine_cells']:
            self.assertNotIn((x, y, z), world.blocks)
            self.assertNotIn((x, y + 1, z), world.blocks)
            self.assertEqual(world.blocks[x, y - 1, z], 'deepslate')
        self.assertFalse(any(action == 'move_to' for action, _ in world.calls))
        self.assertTrue(state.is_in_sealed_shelter())

    def test_does_not_spend_gravel_when_held_flint_already_meets_quota(self):
        world = MaterialsMine(flint=2, gravel=4)
        ex, state, _ = self.seal(world)
        drive(NightMineMaterials(item='flint', count=2), ex, state)
        self.assertEqual((state.count('flint'), state.count('gravel')), (2, 4))
        self.assertEqual(ex.acts, [])

    def test_bucket_needs_no_memo_and_fills_two_distinct_sources(self):
        world = MaterialsMine(bucket=2)
        ex, state, info = self.seal(world)
        north, south = (0, world.y + 1, -1), (0, world.y + 1, 1)
        world.add_liquid(north)
        world.add_liquid(south)
        world.queue('interact', scoop_lava, scoop_lava)
        skill = NightMineMaterials(item='lava_bucket', count=2)
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(state.count('lava_bucket'), 2)
        self.assertEqual(state.count('bucket'), 0)
        self.assertEqual({tuple(req['pos']) for action, req in world.calls if action == 'interact'}, {north, south})
        self.assertEqual(ex.acts, ['interact', 'interact'])
        world.assert_exhausted()
        self.assert_unchanged_route(world, state, info)

    def test_no_source_miss_scopes_cooldown_by_material_and_shelter(self):
        world = MaterialsMine(bucket=1, gravel=1)
        ex, state, info = self.seal(world)
        info['mining_exhausted'] = True
        state.set_sealed_shelter(info)
        skill = NightMineMaterials(item='lava_bucket')
        self.assertTrue(skill.can_start(state))
        [deferred] = drive(skill, ex, state)
        self.assertEqual(deferred['op'], 'night_mine_material_deferred')
        self.assertGreater(deferred['retry_after_s'], 0)
        self.assertFalse(NightMineMaterials(item='lava_bucket', count=4).can_start(state))
        self.assertTrue(NightMineMaterials(item='flint').can_start(state))
        self.assertEqual(ex.acts, [])
        self.assert_unchanged_route(world, state, info)
        info = state.get_sealed_shelter()
        branch = (0, world.y, 1)
        info['mine_cells'][branch] = info['pos']
        info['work_air'] += (branch, (0, world.y + 1, 1))
        del world.blocks[branch], world.blocks[0, world.y + 1, 1]
        state.set_sealed_shelter(info)
        world.st['pos'] = [.5, world.y, 1.5]
        state.refresh_status(world, max_age_s=0)
        self.assertFalse(NightMineMaterials(item='lava_bucket').can_start(state))

    def test_source_that_stays_in_place_after_interaction_is_deferred(self):
        world = MaterialsMine(bucket=1)
        ex, state, info = self.seal(world)
        cell = (0, world.y + 1, 1)
        world.add_liquid(cell)
        world.queue('interact', {'changed': False})
        skill = NightMineMaterials(item='lava_bucket')

        records = drive(skill, ex, state)

        self.assertEqual(records[-1]['op'], 'night_mine_material_deferred')
        self.assertFalse(skill.can_start(state))
        self.assertEqual(state.count('bucket'), 1)
        self.assertEqual(state.count('lava_bucket'), 0)
        self.assertEqual(world.blocks[cell], 'lava')
        self.assert_unchanged_route(world, state, info)

    def test_unknown_material_faces_get_one_probe_then_negative_evidence_blocks_dispatch(self):
        world = MaterialsMine()
        ex, state, _ = self.seal(world)
        skill = NightMineMaterials(item='flint')
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertFalse(skill.can_start(state))
        self.assertEqual(ex.acts, [])

    def test_deep_low_health_blocks_lava_and_obsidian_but_not_flint(self):
        world = MaterialsMine(bucket=1, gravel=1)
        ex, state, _ = self.seal(world)
        world.st['health'] = 11
        state.refresh_status(world, max_age_s=0)
        for item in ('lava_bucket', 'obsidian'):
            skill = NightMineMaterials(item=item)
            self.assertFalse(skill.can_start(state))
            with self.assertRaises(Replan):
                drive(skill, ex, state)
        self.assertTrue(NightMineMaterials(item='flint').can_start(state))
        self.assertEqual(ex.acts, [])

    def test_lava_rejects_unknown_level_and_foreign_face(self):
        for danger in ('flowing', 'no_level', 'air', 'water', 'lava'):
            with self.subTest(danger=danger):
                world = MaterialsMine(bucket=1)
                ex, state, info = self.seal(world)
                cell = (0, world.y + 1, 1)
                behind = (0, world.y + 1, 2)
                world.add_liquid(cell, level=1 if danger == 'flowing' else 0)
                if danger == 'no_level':
                    del world.levels[cell]
                elif danger != 'flowing':
                    world.blocks[behind] = danger
                [deferred] = drive(NightMineMaterials(item='lava_bucket'), ex, state)
                self.assertEqual(deferred['op'], 'night_mine_material_deferred')
                self.assertEqual(ex.acts, [])
                self.assert_unchanged_route(world, state, info)

    def test_missing_seal_marks_retreat_without_action(self):
        world = MaterialsMine(bucket=1)
        ex, state, info = self.seal(world)
        del world.blocks[info['exit_plan']['seal_cells'][0]]
        with self.assertRaises(Replan):
            drive(NightMineMaterials(item='lava_bucket'), ex, state)
        self.assertTrue(state.get_sealed_shelter()['retreat'])
        self.assertEqual(ex.acts, [])

    def test_obsidian_requires_pick_tier_and_retains_exit_uses(self):
        world = MaterialsMine(water_bucket=1)
        ex, state, info = self.seal(world)
        cell = (0, world.y + 1, 1)
        world.blocks[cell] = 'obsidian'
        skill = NightMineMaterials(item='obsidian')
        self.assertTrue(skill.can_start(state))
        world.pick_uses['diamond_pickaxe'] = info['exit_pick_uses']
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self.assertFalse(skill.can_start(state))
        world.pick_uses['diamond_pickaxe'] += 1
        state.invalidate_inventory()
        state.refresh_inventory(world)
        world.queue('dig', drop('obsidian', 'diamond_pickaxe'))
        drive(skill, ex, state)
        self.assertEqual(state.count('obsidian'), 1)
        self.assertEqual(ex.acts, ['dig'])
        self.assert_unchanged_route(world, state, info)

    def test_obsidian_rejects_floor_fluid_and_receipt_without_actual_drop(self):
        for danger in ('floor', 'lava', 'no_drop'):
            with self.subTest(danger=danger):
                world = MaterialsMine()
                ex, state, info = self.seal(world)
                cell = (0, world.y + 1, 1)
                if danger == 'floor':
                    cell = (0, world.y - 1, 0)
                elif danger == 'lava':
                    world.add_liquid((0, world.y + 1, 2))
                else:
                    world.queue('dig', drop('obsidian', 'diamond_pickaxe', deposit=False))
                world.blocks[cell] = 'obsidian'
                with self.assertRaises(Replan):
                    drive(NightMineMaterials(item='obsidian'), ex, state)
                self.assertEqual(ex.acts, ['dig'] if danger == 'no_drop' else [])
                self.assertEqual(state.count('obsidian'), 0)
                if danger != 'floor':
                    self.assert_unchanged_route(world, state, info)

    def cast_site(self, world, state, info):
        y = world.y
        lava, water = (0, y, 1), (1, y, 1)
        mouths = ((0, y + 1, 1), (1, y + 1, 1))
        world.st['pos'] = [.688, y, .699]
        world.add_liquid(lava)
        for cell in (water, *mouths):
            del world.blocks[cell]
        info['work_air'] += mouths
        state.set_sealed_shelter(info)
        state.refresh_status(world, max_age_s=0)
        return lava, water

    def test_cast_pocket_cools_recovers_water_and_mines_without_movement(self):
        world = MaterialsMine(water_bucket=1)
        ex, state, info = self.seal(world)
        lava, water = self.cast_site(world, state, info)

        def pour(world, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (water, 'water_bucket'))
            world.add_liquid(water, 'water')
            world.blocks[lava] = 'obsidian'
            world.items.update(water_bucket=0, bucket=1)
            return {'target': pos, 'changed': True}

        def recover(world, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (water, 'bucket'))
            del world.blocks[water], world.levels[water]
            world.items.update(water_bucket=1, bucket=0)
            return {'target': pos, 'changed': True}

        world.queue('interact', pour, recover)
        world.queue('dig', drop('obsidian', 'diamond_pickaxe'))
        observe_block(ex, lava, force=True)
        skill = NightMineMaterials(item='obsidian')
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ['interact', 'interact', 'dig'])
        self.assertEqual(state.count('obsidian'), 1)
        self.assertEqual(state.count('water_bucket'), 1)
        self.assertNotIn(water, world.blocks)
        self.assert_unchanged_route(world, state, info)

    def test_cast_rejects_uncontained_water_face(self):
        world = MaterialsMine(water_bucket=1)
        ex, state, info = self.seal(world)
        _, (_, y, z) = self.cast_site(world, state, info)
        del world.blocks[2, y, z]
        with self.assertRaises(EnvBlocked):
            drive(NightMineMaterials(item='obsidian'), ex, state)
        self.assertEqual(ex.acts, [])
        self.assert_unchanged_route(world, state, info)

    def test_gravel_roll_reuses_recovered_gravel_and_changes_silk_hand(self):
        world = MaterialsMine()
        world.silk = 'diamond_pickaxe'
        ex, state, info = self.seal(world)
        cell = (0, world.y + 1, 1)
        world.blocks[cell] = 'gravel'
        skill = NightMineMaterials(item='flint')
        self.assertTrue(skill.can_start(state))  # No pre-seeded gravel memo or voxel observation.
        world.queue('dig', drop('gravel', 'hand'), drop('flint', 'hand'))
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ['equip', 'dig', 'place', 'dig'])
        self.assertEqual(world.held, 'cobblestone')
        self.assertEqual(state.count('flint'), 1)
        self.assertNotIn(cell, world.blocks)
        self.assert_unchanged_route(world, state, info)

    def test_abort_after_gravel_place_leaves_route_dry_and_clear(self):
        world = MaterialsMine(gravel=1)
        ex, state, info = self.seal(world)
        cell = (0, world.y + 1, 1)
        del world.blocks[cell]
        info['work_air'] += (cell,)
        state.set_sealed_shelter(info)
        skill = NightMineMaterials(item='flint')
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last['op'], 'place')
        skill.abort()
        self.assertEqual(world.blocks[cell], 'gravel')
        self.assertEqual(ex.acts, ['place'])
        self.assert_unchanged_route(world, state, info)

    def test_gravel_does_not_dig_under_gravity_column(self):
        world = MaterialsMine()
        ex, state, info = self.seal(world)
        cell = (0, world.y + 1, 1)
        world.blocks[cell] = 'gravel'
        world.blocks[0, world.y + 2, 1] = 'gravel'
        [deferred] = drive(NightMineMaterials(item='flint'), ex, state)
        self.assertEqual(deferred['op'], 'night_mine_material_deferred')
        self.assertEqual(ex.acts, [])
        self.assert_unchanged_route(world, state, info)
