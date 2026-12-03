"""Offline night-respawn replays with falling, attached placement and pillar steps."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base, night_shelter as shelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from tests.test_night_shelter_and_speed import _ShelterGridWorld

CAP, HEAD = (0, 64, 0), (0, 65, 0)
D1, D2, FLOOR = (0, 63, 0), (0, 62, 0), (0, 61, 0)
ANCHOR = (1, 64, 0)
SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def shaft(soil=('grass_block', 'coarse_dirt'), *, support=False):
    blocks = {(x, y, z): 'stone' for x, z in SIDES for y in (62, 63)}
    blocks.update({D1: soil[0], D2: soil[1], FLOOR: 'stone'})
    if support:
        blocks[ANCHOR] = 'stone'
    return blocks


class RefugeWorld(_ShelterGridWorld):
    def __init__(self, **kwargs):
        super().__init__(tod_seq=[18000], **kwargs)
        self.missing_drop = None
        self.after_dig = None

    def dig(self, pos, collect=True, *, stop_on=None):
        cell = tuple(pos)
        res = GridWorld.dig(self, pos, collect=False, stop_on=stop_on)
        x, y, z = map(math.floor, self.st['pos'])
        if cell == (x, y - 1, z):
            self.st['pos'][1] -= 1
        drop = {'grass_block': 'dirt', 'dirt': 'dirt', 'coarse_dirt': 'coarse_dirt'}.get(res['dug'])
        if collect and drop and cell != self.missing_drop:
            self.items[drop] = self.items.get(drop, 0) + 1
        if self.after_dig:
            self.after_dig(cell)
        return res

    def place(self, item, pos=None, *, stop_on=None):
        x, y, z = pos
        faces = ((0, 1, 0), (0, -1, 0), *((dx, 0, dz) for dx, dz in SIDES))
        if not any(self.blocks.get((x + dx, y + dy, z + dz)) in {
            'stone', 'dirt', 'coarse_dirt', 'grass_block', 'cobblestone', 'clay',
        } for dx, dy, dz in faces):
            raise AssertionError(f'unsupported placement at {pos}')
        if self.st.get('jumping') and tuple(pos) == tuple(map(math.floor, self.st['pos'])):
            self.st['pos'][1] = y + 1.0
        return super().place(item, pos, stop_on=stop_on)

    def get_block(self, pos, *, use_cache=True):
        result = super().get_block(pos, use_cache=use_cache)
        if result['name'] == 'water':
            result['properties'] = {'level': '0'}
        return result

    def move_to(self, *args, pos=None, **kwargs):
        result = super().move_to(*args, pos=pos, **kwargs)
        water = self.blocks.get(tuple(map(math.floor, result['pos']))) == 'water'
        self.st.update(in_water=water, on_ground=not water, oxygen=20)
        return result


def edits(world):
    return [(op, tuple(args['pos'])) for op, args in world.calls if op in ('dig', 'place')]


class NightRespawnBuryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('mcagent.loop.starter_skills.PROTECTED_ZONES', []))
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def plan(self, blocks, stock=None):
        world = RefugeWorld(blocks=blocks)
        cells = [(0, y, 0) for y in range(61, 67)]
        cells.extend((x, y, z) for x, z in SIDES for y in range(62, 67))
        return shelter._plan_emergency_barehand_bury(world.get_blocks_batch(cells), *CAP, stock=stock)

    def death(self, world, state):
        world.st['last_death'] = {'t': 1800000000000}
        state.set_status(world.status())

    def dispatch(self, planner, state):
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, shelter.NightShelter)
        self.assertTrue(skill.args['emergency_bury'])
        skill.args['poll_interval_s'] = 0
        return skill

    def wait_inside(self, skill, ex, state):
        self.addCleanup(skill.abort)
        for _ in range(16):
            before = len(ex.acts)
            self.assertFalse(skill.step(ex, state))
            self.assertLessEqual(len(ex.acts) - before, 1)
            if skill.last['op'] == 'shelter_wait':
                return skill.last['result']['mode']
        self.fail('never reached sealed refuge')

    def test_zero_deaths_explicit_emergency_is_rejected_even_on_valid_ground(self):
        world = RefugeWorld(blocks=shaft())
        ex, state = world.session()
        skill = shelter.NightShelter(emergency_bury=True)
        self.assertFalse(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(edits(world), [])

    def test_preflight_rejects_unproven_floor_open_walls_and_gravity_or_fluid(self):
        for cell, block in ((FLOOR, 'air'), (FLOOR, 'void_air'), (FLOOR, 'water'), (FLOOR, 'sand'),
                            (FLOOR, 'torch'), ((1, 62, 0), 'lava'), ((1, 63, 0), 'air'), (HEAD, 'sand'),
                            ((-1, 64, 0), 'water')):
            with self.subTest(cell=cell, block=block):
                self.assertIsNone(self.plan({**shaft(), cell: block}))

    def test_preflight_counts_material_that_can_actually_be_reclaimed(self):
        self.assertIsNone(self.plan(shaft(('clay', 'clay')), {'dirt': 1}))
        self.assertIsNone(self.plan(shaft(('clay', 'clay'), support=True), {'cobblestone': 2}))
        self.assertIsNotNone(self.plan(shaft(('clay', 'clay'), support=True), {'dirt': 1, 'cobblestone': 1}))
        self.assertIsNotNone(self.plan(shaft(('clay', 'clay')), {'cobblestone': 2, 'dirt': 1}))

    def test_dispatch_seals_and_resumes_at_dawn_with_two_blocks_and_only_needed_anchor_dig(self):
        for support, items, reclaim in [(True, {}, False), (False, {'cobblestone': 1}, False), (False, {}, True)]:
            with self.subTest(support=support, items=items):
                world = RefugeWorld(blocks=shaft(support=support), items=items)
                ex, state = world.session()
                planner = CampaignPlanner(strategy='legacy')
                self.death(world, state)
                skill = self.dispatch(planner, state)
                self.assertEqual(self.wait_inside(skill, ex, state), shelter.BURY_MODE)
                self.assertIn(CAP, world.blocks)
                self.assertEqual(tuple(state.pos), (0.5, 62.0, 0.5))
                skill.abort()
                world.set_dawn(24000)
                state.set_status(world.status())
                leave = planner.select(state, []).skill
                self.assertIsInstance(leave, shelter.NightShelter)
                self.assertFalse(leave.args['emergency_bury'])
                before = len(edits(world))
                drive(leave, ex, state)
                expected = [('dig', CAP)] + ([('dig', ANCHOR)] if reclaim else [])
                self.assertEqual(edits(world)[before:], expected + [('place', D2), ('place', D1)])
                self.assertEqual(ANCHOR in world.blocks, not reclaim)
                self.assertEqual(tuple(state.pos), (0.5, 64.0, 0.5))
                self.assertIsNone(state.get_sealed_shelter())
                self.assertEqual(state.night_deaths_streak, 0)
                self.assertFalse(world.st.get('jumping'))

    def test_missing_drop_and_changed_floor_stop_before_second_excavation(self):
        for missing_drop in (True, False):
            with self.subTest(missing_drop=missing_drop):
                world = RefugeWorld(blocks=shaft())
                ex, state = world.session()
                if missing_drop:
                    world.missing_drop = D1
                else:
                    world.after_dig = lambda cell: world.blocks.pop(FLOOR) if cell == D1 else None
                self.death(world, state)
                with self.assertRaises(Replan):
                    drive(shelter.NightShelter(emergency_bury=True), ex, state)
                self.assertEqual(edits(world), [('dig', D1)])
                self.assertNotIn(CAP, world.blocks)

    def test_fresh_soft_soil_scan_relocates_outside_protected_spawn_column(self):
        dx = 5
        remote = {(x + dx, y, z): name for (x, y, z), name in shaft().items()}
        world = RefugeWorld(blocks={**shaft(), **remote})
        ex, state = world.session()
        memo_for(state).set_spawn(CAP, dimension='overworld')
        self.death(world, state)
        skill = shelter.NightShelter(emergency_bury=True, poll_interval_s=0)
        self.assertEqual(self.wait_inside(skill, ex, state), shelter.BURY_MODE)
        self.assertEqual(tuple(state.get_sealed_shelter()['entrance']), (dx, 64, 0))
        self.assertEqual(world.blocks[D1], 'grass_block')

    def test_dawn_exit_resumes_at_first_pillar_and_checks_fresh_headroom(self):
        world = RefugeWorld(blocks=shaft(support=True))
        ex, state = world.session()
        self.death(world, state)
        enter = shelter.NightShelter(emergency_bury=True, poll_interval_s=0)
        self.wait_inside(enter, ex, state)
        enter.abort()
        world.set_dawn(24000)
        leave = shelter.NightShelter()
        self.addCleanup(leave.abort)
        self.assertFalse(leave.step(ex, state))  # opens the cover
        self.assertFalse(leave.step(ex, state))  # first pillar block
        leave.abort()
        self.assertEqual(tuple(state.pos), (0.5, 63.0, 0.5))
        self.assertFalse(world.st['jumping'])

        world.blocks[HEAD] = 'sand'
        with self.assertRaises(Replan):
            drive(shelter.NightShelter(), ex, state)
        self.assertNotIn(D1, world.blocks)
        world.blocks.pop(HEAD)
        before = len(edits(world))
        drive(shelter.NightShelter(), ex, state)
        self.assertEqual(edits(world)[before:], [('place', D1)])
        self.assertEqual(tuple(state.pos), (0.5, 64.0, 0.5))

    def test_equipped_armor_or_usable_pick_disarms_emergency(self):
        world = RefugeWorld(blocks=shaft())
        _, state = world.session()
        self.death(world, state)
        skill = shelter.NightShelter(emergency_bury=True)
        state.set_status({**world.status(), 'armor_points': 2})
        self.assertFalse(skill.can_start(state))
        state.set_status({**world.status(), 'armor_points': 0})
        world.items['wooden_pickaxe'] = 1
        state.set_inventory(world.inventory())
        self.assertFalse(skill.can_start(state))

    def test_safe_deep_water_fallback_swims_and_releases_jump_on_abort(self):
        water = (4, 64, 0)
        world = RefugeWorld(blocks={D1: 'stone', water: 'water', (4, 63, 0): 'water', (2, 64, 0): 'water'})
        ex, state = world.session()
        self.death(world, state)
        skill = shelter.NightShelter(emergency_bury=True, poll_interval_s=0)
        self.assertEqual(self.wait_inside(skill, ex, state), 'water_refuge')
        self.assertEqual(tuple(state.pos), (4.5, 64.0, 0.5))
        self.assertEqual(edits(world), [])
        skill.abort()
        self.assertFalse(world.st['jumping'])

    def test_focus_and_forced_relocation_do_not_send_exposed_jobs_after_night_death(self):
        for name in ('gather_wood', 'scout_island', 'mine_stone'):
            with self.subTest(name=name):
                world = RefugeWorld(blocks={D1: 'stone'})
                ex, state = world.session()
                planner = CampaignPlanner(mode='focus', focus_skill=name)
                self.death(world, state)
                skill = self.dispatch(planner, state)
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill, ex, state)
                planner.record_environment_block(skill, blocked.exception, state)
                self.assertIsNone(planner.select(state, []).skill)
                self.assertIsNone(planner.make_relocate_skill(state))

    def test_day_death_not_charged_to_dusk_without_intervening_plan(self):
        world = RefugeWorld(blocks=shaft())
        world.set_dawn(6000)
        _, state = world.session()
        self.death(world, state)
        world.set_dawn(12800)
        state.set_status({**world.status(), 'is_day': True})
        self.assertFalse(shelter.NightShelter(emergency_bury=True).can_start(state))
        world.st['last_death'] = {'t': 1800000020000}
        state.set_status({**world.status(), 'is_day': True})
        self.assertTrue(shelter.NightShelter(emergency_bury=True).can_start(state))
        world.set_dawn(6000)
        state.set_status(world.status())
        world.set_dawn(18000)
        state.set_status(world.status())
        self.assertFalse(shelter.NightShelter(emergency_bury=True).can_start(state))
