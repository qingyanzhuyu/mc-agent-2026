import json
import tempfile
import unittest
from contextlib import nullcontext
from math import dist
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import CraftGear, reset_world_memo
from mcagent.runtime import Replan
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.home_room import (
    HomeRoom, active_home, check_home_work, ensure_home_fixture, enter_home, open_home, seal_home,
)
from mcagent.skills.home_room_build import BuildHomeRoom, excavate_home
from mcagent.skills.iron import SmeltIron
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.nav import NoObservedWaypoint
from mcagent.skills.sightline import foot_center
from mcagent.skills.spawn_bed import BindSpawnBed
from mcagent.skills.survival_camp import SleepInBed
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from test_bed_spawn import SpawnBedWorld
from test_hybrid_furnace_lease import FurnaceWorld
from test_loop_soak import RichGridWorld
from test_sprint1_survival_food import FoodWorld
from test_stage2_alt_routes import _station_view


class HomeWorld(GridWorld):
    def __init__(self):
        self.room = HomeRoom((0, 66, -2), (0, 64, 0), (0, 1))
        super().__init__((0.5, 64, -0.5), items={
            'stone_pickaxe': 1, 'crafting_table': 1, 'chest': 1,
            'furnace': 1, 'cobblestone': 8, 'white_bed': 1,
        }, blocks={(x, y, z): 'stone' for x in range(-3, 4)
                   for y in range(62, 68) for z in range(-3, 6)})
        self.st.update(dimension='overworld', is_day=False, time_of_day=14000)
        for y in (64, 65, 66):
            self.blocks.pop((0, y, -1))

    def place(self, item, pos=None, *, stop_on=None):
        receipt = super().place(item, pos, stop_on=stop_on)
        if item == 'white_bed':
            self.blocks[self.room.bed_head] = item
        return receipt

    def get_block(self, pos):
        block = super().get_block(pos)
        if block['name'] == 'white_bed':
            block['properties'] = {'facing': 'south', 'occupied': False,
                                   'part': 'foot' if tuple(pos) == self.room.bed_foot else 'head'}
        return block

    def advancements(self, **kwargs):
        return {'ready': True, 'advancements': (
            [{'id': 'minecraft:adventure/sleep_in_bed', 'status': 'completed'}]
            if self.st.get('is_sleeping') else []
        )}

    def interact(self, pos=None, item=None, entity_id=None, *, stop_on=None):
        assert tuple(pos) == self.room.bed_foot
        assert self.blocks[self.room.bed_head] == 'white_bed'
        self.calls.append(('interact', {'pos': tuple(pos)}))
        if self.st['is_day']:
            return {'slept': False, 'interacted': True, 'daytime': True}
        assert self.blocks[self.room.door] == self.blocks[self.room.cell(0, dy=1)] == 'cobblestone'
        self.st['is_sleeping'] = True
        return {'slept': True}


class HomeRoomTests(unittest.TestCase):
    def test_excavates_two_high_and_repairs_floor_before_entering(self):
        world = HomeWorld()
        ex, state = world.session()
        room = world.room
        floor = (0, 63, 1)
        del world.blocks[floor]
        drive(excavate_home(ex, state, room), ex)
        self.assertEqual(world.blocks[floor], 'cobblestone')
        for x in range(-1, 2):
            for z in range(1, 4):
                for y in (64, 65):
                    self.assertEqual(world.get_block((x, y, z))['name'], 'air')
                self.assertEqual(world.blocks[(x, 66, z)], 'stone')
        self.assertEqual(memo_for(state).get_home_room()['door'], list(room.door))
        self.assertEqual(world.blocks[(2, 64, 2)], 'stone')

    def test_no_room_or_breach_into_water(self):
        world = HomeWorld()
        ex, state = world.session()
        world.blocks[(1, 64, 0)] = 'water'
        with self.assertRaises(Replan):
            drive(excavate_home(ex, state, world.room), ex)
        self.assertIsNone(memo_for(state).get_home_room())
        self.assertEqual(world.blocks[world.room.door], 'stone')

    def test_fixed_stations_persist_and_reuse_after_sealing(self):
        world = HomeWorld()
        ex, state = world.session()
        room = world.room
        drive(excavate_home(ex, state, room), ex)
        for kind in ('crafting_table', 'furnace', 'chest'):
            drive(ensure_home_fixture(ex, state, room, kind), ex)
        self.assertEqual([world.blocks[getattr(room, kind)] for kind in ('furnace', 'chest', 'crafting_table')],
                         ['furnace', 'chest', 'crafting_table'])
        world.st.update(is_day=True, time_of_day=6000)
        drive(BindSpawnBed(), ex, state)
        drive(seal_home(ex, state, room), ex)
        self.assertEqual([world.blocks[room.door], world.blocks[(0, 65, 0)]], ['cobblestone'] * 2)
        world.items.pop('stone_pickaxe')
        state.invalidate_inventory()
        drive(open_home(ex, state, room), ex)
        self.assertEqual(world.get_block(room.door)['name'], 'air')
        world.st['pos'] = [0.5, 64, -0.5]
        placements = sum(op == 'place' for op, _ in world.calls)
        drive(enter_home(ex, state, room), ex)
        drive(ensure_home_fixture(ex, state, room, 'furnace'), ex)
        self.assertEqual(sum(op == 'place' for op, _ in world.calls), placements)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'memo.json'
            memo_for(state).save_checkpoint(path)
            loaded = WorldResourceMemo()
            self.assertTrue(loaded.load_checkpoint(path))
        self.assertEqual(loaded.get_home_room(), memo_for(state).get_home_room())
        for kind, cell in (('bed', room.bed_foot), ('chest', room.chest), ('crafting_table', room.crafting_table),
                           ('furnace', room.furnace)):
            self.assertEqual(loaded.get_camp()[kind], list(cell))
        self.assertEqual(loaded.get_respawn_bed()['pos'], room.bed_head)
        self.assertEqual(loaded.stations('furnace'), [room.furnace])

    def test_invalid_home_room_skips_camp_without_rejecting_checkpoint(self):
        room = HomeWorld().room
        memo = WorldResourceMemo()
        memo.set_home_room(room.entry, room.door, room.forward)
        memo.set_camp((2, 64, 3), dimension='the_nether', chest=(3, 64, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'memo.json'
            memo.save_checkpoint(path)
            data = json.loads(path.read_text(encoding='utf-8'))
            data['camps']['overworld']['pos'] = [1, 66, -2]
            path.write_text(json.dumps(data), encoding='utf-8')
            loaded = WorldResourceMemo()
            self.assertTrue(loaded.load_checkpoint(path))
        self.assertIsNone(loaded.get_camp())
        self.assertEqual(loaded.get_camp(dimension='the_nether')['chest'], [3, 64, 3])

    def test_night_returns_to_room_seals_and_binds_persistent_bed(self):
        world = HomeWorld()
        ex, state = world.session()
        room = world.room
        drive(excavate_home(ex, state, room), ex)
        world.st['pos'] = [0.5, 64, -0.5]
        state.set_status(world.status())
        drive(SleepInBed(repeat=False, reclaim=False), ex, state)
        self.assertTrue(world.st['is_sleeping'])
        self.assertEqual(memo_for(state).get_respawn_bed()['pos'], room.bed_head)
        self.assertEqual(memo_for(state).get_camp()['bed'], list(room.bed_foot))
        self.assertEqual(world.calls[-1], ('interact', {'pos': room.bed_foot}))

    def test_day_can_bind_underground_without_sealing_or_sleeping(self):
        world = HomeWorld()
        ex, state = world.session()
        room = world.room
        drive(excavate_home(ex, state, room), ex)
        world.st.update(is_day=True, time_of_day=6000)
        state.set_status(world.status())
        state.refresh_inventory(world)
        self.assertEqual(BindSpawnBed.blocked(state), '')
        drive(BindSpawnBed(), ex, state)
        self.assertEqual(memo_for(state).get_respawn_bed()['foot'], room.bed_foot)
        self.assertEqual(world.get_block(room.door)['name'], 'air')
        self.assertFalse(world.st.get('is_sleeping', False))

    def test_iron_loads_and_collects_fixed_furnace_without_field_placement(self):
        fixture = HomeWorld()
        ex, state = fixture.session()
        room = fixture.room
        drive(excavate_home(ex, state, room), ex)
        drive(ensure_home_fixture(ex, state, room, 'furnace'), ex)
        world = FurnaceWorld([_station_view(), _station_view(input_count=5)], completed=True,
                             items={'raw_iron': 5, 'coal': 1, 'iron_pickaxe': 1, 'furnace': 1},
                             pos=(0.5, 64, -0.5))
        world.blocks = fixture.blocks.copy()
        world.st.update(dimension='overworld', is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_home_room(room.entry, room.door, room.forward)
        memo.set_camp(room.entry, furnace=room.furnace)
        book = lease_book_for(state)
        with patch.object(book, '_clock', return_value=100.0) as clock:
            drive(SmeltIron(count=5), ex, state)
            lease, = book.active_leases()
            self.assertEqual((lease.pos, lease.count), (room.furnace, 5))
            world.st['pos'] = [0.5, 64, -0.5]
            state.set_status(world.status())
            world.views = [_station_view(output=5)]
            clock.return_value = lease.ready_at
            drive(SmeltIron(collect_only=True), ex, state)
        self.assertEqual(state.count('iron_ingot'), 5)
        self.assertEqual(world.blocks[room.furnace], 'furnace')
        self.assertEqual(state.count('furnace'), 1)
        self.assertFalse(any(op in ('place', 'dig') for op, _ in world.calls))

    def test_builds_from_recorded_mine_and_replaces_only_after_relocation(self):
        world = HomeWorld()
        ex, state = world.session()
        route = [(-3, 67, -1), (-2, 66, -1), (-1, 65, -1), (0, 64, -1)]
        for x, y, z in route:
            for dy in (0, 1, 2):
                world.blocks.pop((x, y + dy, z), None)
        uncut = world.blocks.copy()

        def install_shaft(shift):
            stairs = [(x + shift, y, z) for x, y, z in route]
            x, y, z = stairs[0]
            world.st.update(pos=[x + .5, y, z + .5], is_day=True, time_of_day=6000)
            state.set_status(world.status())
            state.refresh_inventory(world)
            memo_for(state).set_mine_shaft(stairs[0], lowest_pos=stairs[-1], heading=(1, 0), route=stairs)
            record_mine_trail(state, list(map(foot_center, stairs)), scope=state.world_scope(),
                              dry_descent=True, surface_entry=True)
            return stairs

        first = install_shaft(0)
        self.assertEqual(BuildHomeRoom.blocked(state), '')
        drive(BuildHomeRoom(), ex, state)
        old = active_home(state)
        self.assertEqual(old.route, tuple(first))
        state.refresh_inventory(world)
        self.assertIn('已有室内据点', BuildHomeRoom.blocked(state))
        self.assertEqual(memo_for(state).get_camp()['furnace'], list(old.furnace))

        world.blocks.update({(x + 240, y, z): block for (x, y, z), block in uncut.items()})
        second = install_shaft(240)
        drive(BuildHomeRoom(), ex, state)
        self.assertEqual(active_home(state).route, tuple(second))
        self.assertIsNone(memo_for(state).get_camp()['furnace'])
        self.assertEqual(world.blocks[old.furnace], 'furnace')

    def test_200_block_limit_uses_horizontal_distance(self):
        world = HomeWorld()
        _, state = world.session()
        room = world.room
        memo_for(state).set_home_room(room.entry, room.door, room.forward)
        self.assertEqual(active_home(state, {**state.st, 'pos': [200, -40, -2]}), room)
        self.assertIsNone(active_home(state, {**state.st, 'pos': [201, 64, -2]}))

    def test_active_home_skips_blocked_shaft_entry_until_its_cooldown_expires(self):
        world = HomeWorld()
        _, state = world.session()
        room = world.room
        memo = memo_for(state)
        memo.set_home_room(room.entry, room.door, room.forward)
        with patch.object(memo, '_clock', return_value=100.0) as clock:
            for _ in range(2):
                memo.mark_unreachable(room.entry, category='mine_shaft_entry', error_code='shaft_entry_blocked')
            clock.return_value = 1899.0
            self.assertIsNone(active_home(state))
            clock.return_value = 1900.0
            self.assertEqual(active_home(state), room)


class HomeFieldWorkTests(unittest.TestCase):
    room = HomeRoom((0, 65, -2), (0, 64, 0), (0, 1))

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    @staticmethod
    def field_floor(world):
        x = int(world.st['pos'][0])
        for dx in range(-4, 5):
            for z in range(-4, 5):
                world.blocks.setdefault((x + dx, 63, z), 'stone')

    def session(self, world, *, furnace=None):
        world.st.update(dimension='overworld', is_day=True, time_of_day=6000)
        self.field_floor(world)
        ex, state = world.session()
        room = self.room
        memo = memo_for(state)
        memo.set_home_room(room.entry, room.door, room.forward)
        if furnace is not None:
            memo.set_camp(room.entry, furnace=room.furnace)
            memo.record_station('furnace', furnace)
        return ex, state

    def test_iron_uses_daytime_field_furnace_without_an_indoor_check(self):
        for x in (100, 201):
            with self.subTest(x=x):
                field = (x + 2, 64, 0)
                world = FurnaceWorld([_station_view(), _station_view(input_count=5)], completed=True,
                                     items={'raw_iron': 5, 'coal': 1, 'iron_pickaxe': 1},
                                     pos=(x + .5, 64, .5))
                world.blocks = {field: 'furnace', self.room.furnace: 'furnace'}
                ex, state = self.session(world, furnace=field)
                with patch('mcagent.skills.home_room.check_home_work',
                           side_effect=AssertionError('outdoor iron ran the indoor check')):
                    drive(SmeltIron(count=5), ex, state)
                lease, = lease_book_for(state).active_leases()
                self.assertEqual(lease.pos, field)
                self.assertNotIn('move_to', ex.acts)

    def test_iron_falls_back_to_field_furnace_after_indoor_health_check(self):
        field = (2, 64, 1)
        world = FurnaceWorld([_station_view(), _station_view(input_count=5)], completed=True,
                             items={'raw_iron': 5, 'coal': 1, 'iron_pickaxe': 1},
                             pos=foot_center(self.room.stand))
        world.blocks = {field: 'furnace', self.room.furnace: 'furnace'}
        world.st['health'] = 13
        ex, state = self.session(world, furnace=field)
        with self.assertRaisesRegex(Replan, 'night_work_safety.*health'):
            check_home_work(state, state.snapshot())
        drive(SmeltIron(count=5), ex, state)
        lease, = lease_book_for(state).active_leases()
        self.assertEqual(lease.pos, field)
        self.assertNotIn('move_to', ex.acts)

    def test_optional_home_lease_refusal_does_not_discard_the_batch_or_block_field_iron(self):
        field = (22, 64, 0)
        world = FurnaceWorld([_station_view(), _station_view(input_count=5)], completed=True,
                             items={'raw_iron': 5, 'coal': 1, 'iron_pickaxe': 1}, pos=(20.5, 64, .5))
        world.blocks = {field: 'furnace', self.room.furnace: 'furnace'}
        world.st['health'] = 13
        ex, state = self.session(world, furnace=field)
        book = lease_book_for(state)
        home_lease = book.register_lease(self.room.furnace, input_item='raw_iron', count=2, consumer='smelt_iron',
                                         ready_at=0)
        drive(SmeltIron(count=5), ex, state)
        self.assertIs(book.get_lease(self.room.furnace), home_lease)
        self.assertIsNotNone(book.get_lease(field))
        self.assertNotIn('move_to', ex.acts)

    def test_food_uses_field_furnace_outdoors_and_after_indoor_check_failure(self):
        for start, hp in (((100.5, 64, .5), 20), (foot_center(self.room.stand), 13)):
            with self.subTest(start=start):
                field = (int(start[0]) + 2, 64, int(start[2]))
                world = FoodWorld(pos=start, items={'mutton': 1, 'coal': 1},
                                  blocks={field: 'furnace', self.room.furnace: 'furnace'}, health=hp)
                ex, state = self.session(world, furnace=field)
                no_home_check = patch('mcagent.skills.home_room.check_home_work',
                                      side_effect=AssertionError('outdoor food ran the indoor check'))
                with no_home_check if hp == 20 else nullcontext():
                    drive(GatherFood(hunt=False, target_cooked=1), ex, state)
                self.assertEqual(state.count('cooked_mutton'), 1)
                targets = {tuple(req['target']['pos']) for op, req in world.calls if op == 'window_act'}
                self.assertEqual(targets, {field})
                self.assertNotIn('move_to', ex.acts)

    def test_bread_uses_temporary_table_after_indoor_check_failure(self):
        world = FoodWorld(pos=foot_center(self.room.stand), health=13,
                          blocks={self.room.crafting_table: 'crafting_table'},
                          items={'wheat': 3, 'crafting_table': 1, 'stone_pickaxe': 1})
        ex, state = self.session(world)
        memo_for(state).set_camp(self.room.entry, crafting_table=self.room.crafting_table)
        steps = drive(GatherFood(cook=False, target_restore=4)._craft_hay(ex, state, monotonic() + 20), ex)
        temporary, = (tuple(step['pos']) for step in steps if step['op'] == 'place')
        self.assertNotEqual(temporary, self.room.crafting_table)
        self.assertEqual(world.blocks[self.room.crafting_table], 'crafting_table')
        self.assertEqual(state.count('bread'), 1)

    def test_daylight_bind_uses_local_site_outdoors_and_after_unusable_room_stance(self):
        for start, bed in (((100.5, 64, .5), (102, 64, 0)), ((-.5, 64, 1.5), (-2, 64, 1))):
            with self.subTest(start=start):
                world = SpawnBedWorld(pos=start, blocks={self.room.stand: 'stone'})
                head = (bed[0], bed[1], bed[2] + 1)
                world.install_bed(bed, head)
                ex, state = self.session(world)
                memo_for(state).record_station('white_bed', bed)
                if self.room.contains(start):
                    memo_for(state).set_camp(self.room.entry, bed=self.room.bed_foot)
                    self.assertEqual(BindSpawnBed.blocked(state), '')
                    drive(BindSpawnBed(), ex, state)
                else:
                    with patch('mcagent.skills.spawn_bed.check_home_work',
                               side_effect=AssertionError('outdoor bind ran the indoor check')):
                        self.assertEqual(BindSpawnBed.blocked(state), '')
                        drive(BindSpawnBed(), ex, state)
                self.assertEqual(memo_for(state).get_respawn_bed()['pos'], head)
                self.assertNotIn('place', ex.acts)

    def test_daylight_field_bind_can_craft_a_bed_inside_the_home_catchment(self):
        world = SpawnBedWorld(pos=(100.5, 64, .5),
                              items={'white_wool': 3, 'oak_planks': 3, 'crafting_table': 1, 'stone_pickaxe': 1})
        ex, state = self.session(world)
        self.assertEqual(BindSpawnBed.blocked(state), '')
        with patch('mcagent.skills.home_room.check_home_work',
                   side_effect=AssertionError('outdoor bed crafting ran the indoor check')):
            drive(BindSpawnBed(), ex, state)
        bound = memo_for(state).get_respawn_bed()
        self.assertLessEqual(dist((100, 64, 0), bound['foot']), 6)
        self.assertNotEqual(bound['foot'], self.room.bed_foot)

    def test_iron_does_not_fall_back_through_a_sealed_home(self):
        world = FurnaceWorld([], completed=True, items={'raw_iron': 5, 'coal': 1, 'iron_pickaxe': 1},
                             pos=foot_center(self.room.stand))
        world.blocks = {self.room.furnace: 'furnace', self.room.door: 'cobblestone',
                        self.room.cell(0, dy=1): 'cobblestone'}
        world.st['health'] = 13
        ex, state = self.session(world)
        with self.assertRaises(Replan):
            drive(SmeltIron(count=5), ex, state)
        self.assertEqual(ex.acts, [])

    def test_bind_does_not_fall_back_through_a_sealed_home(self):
        world = SpawnBedWorld(pos=(-.5, 64, 1.5), items={'white_bed': 1},
                              blocks={self.room.stand: 'stone', self.room.door: 'cobblestone',
                                      self.room.cell(0, dy=1): 'cobblestone'})
        ex, state = self.session(world)
        with self.assertRaisesRegex(Replan, '踏格'):
            drive(BindSpawnBed(), ex, state)
        self.assertEqual(ex.acts, [])

    def test_bind_does_not_swallow_an_interrupted_move_inside_home(self):
        start = (-.5, 64, 1.5)
        world = SpawnBedWorld(pos=start, items={'white_bed': 1})
        ex, state = self.session(world)
        interrupted = ApiError('interrupted', 'movement stopped', {'interrupted_by': 'hurt'})
        with patch.object(world, 'move_to', side_effect=interrupted), self.assertRaises(Replan):
            drive(BindSpawnBed(), ex, state)
        self.assertEqual(ex.acts, ['move_to'])
        self.assertIsNone(memo_for(state).get_respawn_bed())


class HomeApproachWorld(RichGridWorld):
    def __init__(self, start_distance, *, sound_entry=True):
        self.room = HomeRoom((0, 66, -2), (0, 64, 1), (0, 1),
                             ((0, 66, -2), (0, 65, -1), (0, 64, 0)))
        self.entry_floor = (0, 65, -2)
        self.entry_reads = []
        super().__init__(pos=(0.5 - start_distance, 66, -1.5),
                         items={'stone_pickaxe': 1, 'crafting_table': 1, 'cobblestone': 8},
                         blocks={(x, 65, z): 'stone' for x in range(-start_distance - 2, 2)
                                 for z in range(-4, -1)})
        self.blocks.update({(0, 64, -1): 'stone', (0, 63, 0): 'stone',
                            (0, 63, 1): 'stone', (0, 63, 2): 'stone'})
        self.st.update(dimension='overworld', is_day=True, time_of_day=6000)
        if not sound_entry:
            del self.blocks[self.entry_floor]

    def session(self):
        ex, state = super().session()
        room = self.room
        memo_for(state).set_home_room(room.entry, room.door, room.forward, route=room.route)
        return ex, state

    def get_block(self, pos):
        if tuple(pos) == self.entry_floor:
            distance = dist(self.st['pos'], foot_center(self.room.entry))
            self.entry_reads.append(distance)
            if distance > 24:
                raise ApiError('not_loaded', 'home entry chunk not loaded')
        return super().get_block(pos)


class HomeApproachTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_enter_home_waits_for_dry_landing_before_returning(self):
        world = HomeApproachWorld(20)
        landing_pos = list(world.st['pos'])
        world.st.update(on_ground=False, pos=[landing_pos[0], landing_pos[1] + 0.5, landing_pos[2]])
        ex, state = world.session()

        def land(_delay):
            world.st.update(on_ground=True, pos=landing_pos)

        with patch('mcagent.skills.field.time.sleep', side_effect=land):
            drive(enter_home(ex, state, world.room), ex)
        self.assertEqual(tuple(state.pos), foot_center(world.room.stand))

    def test_enter_home_rejects_stance_if_bot_does_not_land(self):
        world = HomeApproachWorld(20)
        world.st['on_ground'] = False
        ex, state = world.session()
        with patch('mcagent.skills.field.time.sleep'), self.assertRaisesRegex(
            Replan, '室内据点作业须确认主世界干燥安全站位'
        ):
            drive(enter_home(ex, state, world.room), ex)
        self.assertEqual(ex.acts, [])

    def test_far_return_checks_entry_only_after_approaching(self):
        world = HomeApproachWorld(100)
        ex, state = world.session()
        drive(enter_home(ex, state, world.room), ex)
        self.assertEqual(tuple(state.pos), foot_center(world.room.stand))
        self.assertLessEqual(world.entry_reads[0], 16)

    def test_far_return_stops_short_if_entry_has_no_support(self):
        world = HomeApproachWorld(100, sound_entry=False)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, '返家前未确认井口落脚'):
            drive(enter_home(ex, state, world.room), ex)
        self.assertGreater(world.entry_reads[0], 0)
        self.assertLessEqual(world.entry_reads[0], 16)
        self.assertNotEqual(tuple(state.pos), foot_center(world.room.entry))
        self.assertIsNone(active_home(state))

    def test_smelt_iron_falls_back_to_local_furnace_after_blocked_home_approach(self):
        approach = HomeApproachWorld(60)
        room = approach.room
        world = FurnaceWorld([_station_view(), _station_view(input_count=5)], completed=True,
                             pos=tuple(approach.st['pos']))
        # A remembered batch still warrants a home approach; a new batch uses the field furnace.
        # Leave a valid entry and a local floor, but no landing in the first-hop corridor.
        world.blocks = {cell: kind for cell, kind in approach.blocks.items() if cell[0] <= -56 or cell[0] >= 0}
        local_furnace = (-59, 66, -3)
        world.blocks.update({local_furnace: 'furnace', room.furnace: 'furnace'})
        world.st.update(dimension='overworld', is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_home_room(room.entry, room.door, room.forward, route=room.route)
        book = lease_book_for(state)
        home_lease = book.register_lease(room.furnace, input_item='raw_iron', count=2, consumer='smelt_iron',
                                         ready_at=0)
        with patch.object(memo, '_clock', return_value=100.0) as clock:
            with self.assertRaises(NoObservedWaypoint):
                drive(SmeltIron(count=5), ex, state)
            clock.return_value = 399.0
            self.assertIsNone(active_home(state))
            drive(SmeltIron(count=5), ex, state)
            self.assertIs(book.get_lease(room.furnace), home_lease)
            self.assertEqual(book.get_lease(local_furnace).count, 5)
            self.assertNotIn('move_to', ex.acts)
            clock.return_value = 400.0
            self.assertEqual(active_home(state), room)

    def test_craft_gear_places_local_table_when_home_is_too_far(self):
        world = HomeApproachWorld(100)
        ex, state = world.session()
        self.assert_crafts_at_temporary_table(world, ex, state)
        self.assertEqual(world.entry_reads, [])

    def test_craft_gear_prefers_reachable_table_to_returning_home(self):
        world = HomeApproachWorld(20)
        world.blocks[(-19, 66, -2)] = 'crafting_table'
        ex, state = world.session()
        drive(CraftGear(item='furnace'), ex, state)
        self.assertEqual(state.count('furnace'), 1)
        self.assertNotIn('move_to', ex.acts)
        self.assertNotIn('place', ex.acts)

    def test_craft_gear_uses_fixed_table_when_home_is_near(self):
        world = HomeApproachWorld(20)
        world.blocks[world.room.crafting_table] = 'crafting_table'
        ex, state = world.session()
        drive(CraftGear(item='furnace'), ex, state)
        self.assertEqual(state.count('furnace'), 1)
        self.assertEqual(tuple(state.pos), foot_center(world.room.stand))
        self.assertNotIn('place', ex.acts)

    def test_craft_gear_uses_fixed_table_after_landing(self):
        world = HomeApproachWorld(20)
        world.blocks[world.room.crafting_table] = 'crafting_table'
        landing_pos = list(world.st['pos'])
        world.st.update(on_ground=False, pos=[landing_pos[0], landing_pos[1] + 0.5, landing_pos[2]])
        ex, state = world.session()

        def land(_delay):
            if not world.st['on_ground']:
                self.assertEqual(ex.acts, [])
                world.st.update(on_ground=True, pos=landing_pos)

        with patch('mcagent.skills.field.time.sleep', side_effect=land):
            drive(CraftGear(item='furnace'), ex, state)
        self.assertEqual(state.count('furnace'), 1)
        self.assertEqual(tuple(state.pos), foot_center(world.room.stand))
        self.assertNotIn('place', ex.acts)

    def test_craft_gear_places_local_table_when_near_home_entry_is_unsafe(self):
        world = HomeApproachWorld(20, sound_entry=False)
        ex, state = world.session()
        self.assert_crafts_at_temporary_table(world, ex, state)
        self.assertEqual(world.entry_reads[0], 20)

    def test_craft_gear_does_not_fall_back_after_return_is_interrupted(self):
        world = HomeApproachWorld(20)
        ex, state = world.session()
        interrupted = ApiError('interrupted', 'movement stopped', {'interrupted_by': 'hurt'})
        with patch.object(world, 'move_to', side_effect=interrupted), self.assertRaises(Replan):
            drive(CraftGear(item='furnace'), ex, state)
        self.assertNotIn('place', ex.acts)
        self.assertEqual(state.count('furnace'), 0)
        self.assertEqual(active_home(state), world.room)

    def assert_crafts_at_temporary_table(self, world, ex, state):
        start = tuple(state.pos)
        steps = drive(CraftGear(item='furnace'), ex, state)
        table, = (step['pos'] for step in steps if step['op'] == 'place')
        self.assertLessEqual(dist(start, foot_center(table)), 3)
        self.assertNotEqual(tuple(table), world.room.crafting_table)
        self.assertNotIn('move_to', ex.acts)
        self.assertEqual(state.count('furnace'), 1)
