import unittest
from math import floor
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron
from mcagent.skills.night_shelter import NightShelter, safe_for_night_work
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from mcagent.skills.workstations import temp_station
from tests.test_client_get_section import bind_sections
from tests.test_night_productive_and_box import _ProductiveWorld, _rock_floor
from tests.test_sprint15_shelter_and_fixes import _Sprint15World
from tests.test_underground_night import MineWorld, actions


class FurnaceMineWorld(MineWorld):
    window_view = _Sprint15World.window_view
    window_act = _Sprint15World.window_act

    def __init__(self):
        super().__init__(y=-40)
        self.furnace_in, self.furnace_out, self.furnace_fuel = {}, {}, {}
        self.containers = {}


class NightMineWorkTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def seal(self, world):
        ex, state = world.underground_session()
        planner = RulePlanner()
        drive(planner.choose(state).skill, ex, state)
        self.assertTrue(state.is_in_sealed_shelter())
        world.items.pop('bread', None)
        state.set_inventory(world.inventory())
        world.calls.clear()
        return ex, state, planner

    def test_long_iron_trip_at_nightfall_seals_then_mines_without_returning(self):
        world = FurnaceMineWorld()
        world.items.update(coal=2, furnace=1)
        world.st.update(time_of_day=9000, is_day=True)
        ex, state = world.underground_session()
        planner = RulePlanner()
        trip = SmeltIron(count=12)
        collect = trip._collect_long
        root = state.pos[:]

        def collect_at_dusk(*args):
            world.st.update(time_of_day=13000, is_day=False)
            yield from collect(*args)

        with patch.object(trip, '_collect_long', side_effect=collect_at_dusk):
            drive(trip, ex, state)

        self.assertEqual(state.pos, root)
        info = state.get_sealed_shelter()
        self.assertIsNotNone(info)
        plugs = info['exit_plan']['seal_cells']
        self.assertEqual(set(actions(world)), {('place', p) for p in plugs})
        ore = (0, world.y, -1)
        world.blocks[ore] = 'iron_ore'
        world.invalidate_block_cache(ore)
        choice = planner.choose(state)
        self.assertEqual(choice.skill.name, 'smelt_iron', choice.reason)
        drive(choice.skill, ex, state)
        self.assertGreater(state.count('raw_iron'), 0)
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))

    def test_optional_material_miss_cools_the_seal_without_holding_up_branch_work(self):
        cases = (('enter_the_nether', 'flint', {}),
                 ('lava_bucket', 'lava_bucket', {'bucket': 1}))
        for goal, item, stock in cases:
            with self.subTest(item=item):
                world = MineWorld(y=5, pick='iron_pickaxe', cobble=32)
                world.items.update(shield=1, diamond=4, iron_ingot=3, **stock)
                world.st['armor_points'] = 2
                ex, state, _ = self.seal(world)
                planner = RulePlanner(ledger=(GOAL_MAP[goal],))
                with patch('mcagent.skills.night_mine_materials.monotonic', return_value=1000):
                    choice = planner.choose(state)
                    self.assertEqual((choice.skill.name, choice.skill.args['item']), ('night_mine_materials', item))
                    records = drive(choice.skill, ex, state)
                    self.assertIn('night_mine_material_deferred', [row['op'] for row in records])
                    self.assertEqual(state.count(item), 0)
                    work = planner.choose(state)
                    self.assertEqual(work.skill.name, 'night_mine_branch', work.reason)
                    drive(work.skill, ex, state)
                    self.assertFalse(choice.skill.can_start(state))

    def test_sealed_mine_with_carried_furnace_opens_one_safe_work_nook(self):
        world = FurnaceMineWorld()
        ex, state, _ = self.seal(world)
        planner = RulePlanner(gate_first_iron=True)
        world.items.update(raw_iron=3, coal=1, furnace=1, crafting_table=1, stick=2)
        state.set_inventory(world.inventory())
        plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'smelt_shelter_iron')
        book = lease_book_for(state)
        now = 0.0

        def finish_batch(_):
            nonlocal now
            pos, = world.furnace_in
            now = book.get_lease(pos).ready_at
            world.furnace_in[pos].clear()
            world.furnace_fuel[pos].clear()
            world.furnace_out[pos] = {'iron_ingot': 3}

        with (patch.object(book, '_clock', lambda: now),
              patch('mcagent.skills.shelter_work.monotonic', lambda: now),
              patch('mcagent.skills.shelter_work.sleep', side_effect=finish_batch)):
            drive(skill, ex, state)

        pos, = world.furnace_in
        self.assertEqual(actions(world), [('dig', pos), ('place', pos), ('dig', pos)])
        self.assertIn(pos, state.get_sealed_shelter()['work_air'])
        self.assertEqual(state.count('iron_ingot'), 3)

        def craft_pick(world, *, item, count, **_):
            self.assertEqual((item, count), ('iron_pickaxe', 1))
            self.assertEqual(world.blocks.get(pos), 'crafting_table')
            world.items['iron_ingot'] -= 3
            world.items['stick'] -= 2
            world.items[item] = 1
            return {'crafted': item, 'gained': 1, 'used_table': True}

        world.calls.clear()
        world.queue('craft', craft_pick)
        choice = planner.choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args['item']), ('craft_iron_gear', 'iron_pickaxe'))
        drive(choice.skill, ex, state)
        self.assertEqual(state.count('iron_pickaxe'), 1)
        self.assertEqual(actions(world), [('place', pos), ('dig', pos)])
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))

    def test_first_iron_pick_carves_an_off_route_table_nook_from_logs(self):
        world = FurnaceMineWorld()
        ex, state, _ = self.seal(world)
        world.items.update(iron_ingot=3, stick=2, birch_log=1)
        state.set_inventory(world.inventory())
        plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']

        def craft(world, *, item, count, **_):
            inputs = {
                'birch_planks': {'birch_log': 1},
                'crafting_table': {'birch_planks': 4},
                'iron_pickaxe': {'iron_ingot': 3, 'stick': 2},
            }
            for name, used in inputs[item].items():
                self.assertGreaterEqual(world.items.get(name, 0), used)
                world.items[name] -= used
            if item == 'iron_pickaxe':
                self.assertTrue(any(name == 'crafting_table' and cell not in plugs
                                    for cell, name in world.blocks.items()))
            world.items[item] = 4 if item == 'birch_planks' else 1
            return {'crafted': item, 'gained': world.items[item], 'used_table': item == 'iron_pickaxe'}

        world.queue('craft', craft, craft, craft)
        choice = RulePlanner(gate_first_iron=True).choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args['item']), ('craft_iron_gear', 'iron_pickaxe'))
        steps = drive(choice.skill, ex, state)

        cell, name, collect, _ = world.dug_with[0]
        self.assertEqual((name, collect), ('deepslate', False))
        self.assertEqual(cell[1], world.y)
        self.assertNotIn(cell, state.get_sealed_shelter()['mine_cells'])
        self.assertIn(cell, state.get_sealed_shelter()['work_air'])
        self.assertEqual(actions(world), [('dig', cell), ('place', cell), ('dig', cell)])
        self.assertEqual(state.count('iron_pickaxe'), 1)
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))
        self.assertTrue(any(row['op'] == 'craft' and row['item'] == 'iron_pickaxe' for row in steps))

    def test_missing_table_and_wood_does_not_cut_or_open_the_seal(self):
        from mcagent.skills.iron_gear import CraftIronGear
        from mcagent.skills.workstations import MineTableUnavailable

        world = FurnaceMineWorld()
        ex, state, _ = self.seal(world)
        world.items.update(iron_ingot=3, stick=2)
        state.set_inventory(world.inventory())
        info = state.get_sealed_shelter()
        plugs = info['exit_plan']['seal_cells']
        # A previously observed table is gone by the time execution refreshes the site.
        state.set_sealed_shelter({**info, 'work_stations': {'crafting_table': (0, world.y, 1)}})
        skill = CraftIronGear(item='iron_pickaxe')
        self.assertTrue(skill.can_start(state))
        with self.assertRaisesRegex(MineTableUnavailable, '木板'):
            drive(skill, ex, state)
        self.assertEqual(actions(world), [])
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))

    def test_no_pick_still_collects_iron_before_waiting_in_the_sealed_mine(self):
        world = FurnaceMineWorld()
        pos = (0, -39, -1)
        world.blocks[pos] = 'furnace'
        ex, state, planner = self.seal(world)
        memo_for(state).record_station('furnace', pos)
        world.items.update(raw_iron=2, coal=1)
        del world.items['stone_pickaxe']
        state.set_inventory(world.inventory())
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'smelt_shelter_iron')
        drive(skill, ex, state)
        lease = lease_book_for(state).get_lease(pos)
        world.furnace_in[pos].clear()
        world.furnace_out[pos] = {'iron_ingot': 2}
        with patch('mcagent.skills.shelter_work.monotonic', return_value=lease.ready_at):
            collect = planner.choose(state).skill
            self.assertEqual(collect.name, 'smelt_shelter_iron')
            drive(collect, ex, state)
        hold = planner.choose(state)
        self.assertIsInstance(hold.skill, NightShelter)
        self.assertEqual(state.count('iron_ingot'), 2)
        self.assertEqual(actions(world), [])

    def test_low_health_mines_diamond_without_waiting(self):
        outside = {'id': 42, 'name': 'zombie', 'dist': 4.0}
        for health, food, hostile in ((10, 18, None), (8, 14, outside)):
            with self.subTest(health=health, food=food):
                world = MineWorld(y=-40, pick='iron_pickaxe')
                world.blocks[0, -39, -1] = 'deepslate_diamond_ore'
                ex, state, _ = self.seal(world)
                planner = CampaignPlanner()
                planner.rules.station_client = world
                bind_sections(world, state)
                for h in (-40, -39):
                    world.blocks.pop((4, h, 0))
                world.st.update(health=health, food=food, nearest_hostile=hostile)
                world.hostiles = [{**outside, 'pos': [4.5, -40, 0.5]}] if hostile else []
                state.set_status(world.status())
                self.assertTrue(safe_for_night_work(state, state.st, clear_dist=12))
                choice = planner.select(state, [])
                self.assertIsInstance(choice.skill, MineDiamond, choice.reason)
                drive(choice.skill, ex, state)
                self.assertEqual(state.count('diamond'), 1)
                self.assertTrue(state.is_in_sealed_shelter())

    def test_mines_without_rations_down_to_food_eight(self):
        for food in (10, 8):
            with self.subTest(food=food):
                world = MineWorld(y=-40, pick='iron_pickaxe')
                world.blocks[0, -39, -1] = 'deepslate_diamond_ore'
                ex, state, _ = self.seal(world)
                plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']
                world.st.update(health=12, food=food)
                state.set_status(world.status())

                self.assertTrue(safe_for_night_work(state, state.st, clear_dist=12))
                choice = CampaignPlanner().select(state, [])
                self.assertIsInstance(choice.skill, MineDiamond, choice.reason)
                drive(choice.skill, ex, state)

                self.assertEqual(state.count('diamond'), 1)
                self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))

    def test_low_food_requires_ten_health_and_four_seconds_without_hurt(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        _, state, _ = self.seal(world)
        world.st.update(health=9, food=10)
        state.set_status(world.status())
        self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12))

        world.st.update(health=10)
        state.set_status(world.status())
        now = monotonic()
        state.last_hurt_at = now - 3.5
        state.last_hurt_info = {'source': 'fall'}
        with patch('mcagent.runtime.time.monotonic', return_value=now):
            self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12))
            self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12, min_hp=0))
            state.last_hurt_at = now - 4.5
            self.assertTrue(safe_for_night_work(state, state.st, clear_dist=12))

    def test_daytime_diamond_run_seals_at_dusk_and_resumes_at_low_health(self):
        start, landing, ore = (0, -55, 0), (1, -56, 0), (1, -55, -1)
        world = MineWorld(y=-55, pick='iron_pickaxe')
        world.blocks = {(x, y, z): 'deepslate' for x in range(-2, 5)
                        for y in range(-60, -51) for z in range(-3, 4)}
        world.blocks.update({start: 'air', (0, -54, 0): 'air', ore: 'deepslate_diamond_ore'})
        world.st.update(is_day=True, time_of_day=12599, health=10, food=18)
        world.items['cobblestone'] = 8
        ex, state = world.session()
        active = MineDiamond(count=1)

        def at_dusk():
            while not active.step(ex, state):
                if active.last['op'] == 'move_to' and tuple(map(floor, world.st['pos'])) == landing:
                    memo_for(state).set_mine_shaft(start, lowest_pos=landing, route=(start, landing))
                    world.st.update(is_day=False, time_of_day=12600)
                    state.set_status(world.status())
                yield active.last

        drive(at_dusk(), ex)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(state.count('diamond'), 1)
        writes = actions(world)
        self.assertLess(writes.index(('place', start)), writes.index(('dig', ore)))

    def test_fresh_dusk_status_keeps_an_existing_mine_sealed(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        ore = (0, -39, -1)
        world.blocks[ore] = 'deepslate_diamond_ore'
        ex, state, _ = self.seal(world)
        plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']
        state.set_status({**world.status(), 'is_day': True, 'time_of_day': 12599})
        world.st.update(is_day=False, time_of_day=12600, health=10, food=18)

        skill = MineDiamond(count=1)
        skill.covered_mining = True
        drive(skill, ex, state)

        self.assertEqual(state.count('diamond'), 1)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertFalse(set(plugs) & {pos for op, pos in actions(world) if op == 'dig'})

    def test_eats_available_food_before_working(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        ex, state, planner = self.seal(world)
        world.items['bread'] = 1
        state.set_inventory(world.inventory())
        world.st.update(health=12, food=10)
        state.set_status(world.status())
        self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12))
        choice = planner.choose(state)
        self.assertEqual(choice.skill.name, 'eat_food')

        def eat_bread(world, **request):
            self.assertEqual(request['item'], 'bread')
            world.items.pop('bread')
            world.st['food'] = 15
            return {'used': 'bread', 'food_before': 10, 'food': 15}

        world.queue('use_item', eat_bread)
        drive(choice.skill, ex, state)
        self.assertIsInstance(planner.choose(state).skill, MineDiamond)

    def test_active_cut_stops_for_nearby_hostile_low_health_or_low_food(self):
        for danger in ({'nearest_hostile': {'name': 'zombie', 'dist': 2}}, {'health': 7}, {'food': 7}):
            with self.subTest(danger=danger):
                world = MineWorld(y=-40, pick='iron_pickaxe')
                world.blocks.update({(x, -43, z): 'deepslate' for x, z in ((-1, 0), (0, -1), (1, 0), (0, 1))})
                ex, state, planner = self.seal(world)
                skill = planner.choose(state).skill
                self.assertIsInstance(skill, MineDiamond)
                self.assertFalse(skill.step(ex, state))
                writes = actions(world)
                self.assertEqual(writes[0][0], 'dig')
                world.st.update({'health': 10, 'food': 18, **danger})
                state.set_status(world.status())
                with self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(actions(world), writes)
                self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12))
                hold = CampaignPlanner().select(state, [])
                self.assertIsInstance(hold.skill, NightShelter)
                self.assertTrue(state.is_in_sealed_shelter())

    def test_waits_with_seals_intact_until_safe_work_recovers(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        ex, state, planner = self.seal(world)
        world.st.update(health=10, food=18, nearest_hostile={'name': 'zombie', 'dist': 2})
        state.set_status(world.status())
        hold = planner.choose(state)
        self.assertIsInstance(hold.skill, NightShelter)
        now = 0.0

        def sleep(seconds):
            nonlocal now
            now += seconds
            if now >= 12:
                world.st['nearest_hostile'] = None

        with patch('mcagent.skills.night_shelter.time', SimpleNamespace(monotonic=lambda: now, sleep=sleep)):
            records = drive(hold.skill, ex, state, max_steps=20)

        self.assertTrue(any(record['op'] == 'shelter_wait' for record in records))
        self.assertEqual(actions(world), [])
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertIsInstance(planner.choose(state).skill, MineDiamond)

    def test_unready_mine_waits_until_dawn_then_opens(self):
        for y, food in ((68, 18), (18, 5)):
            with self.subTest(y=y, food=food):
                world = MineWorld(y=y, pick='iron_pickaxe')
                ex, state, planner = self.seal(world)
                plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']
                world.st.update(health=12, food=food)
                state.set_status(world.status())
                hold = planner.choose(state)
                self.assertIsInstance(hold.skill, NightShelter)
                now = 0.0

                def sleep(seconds):
                    nonlocal now
                    now += seconds
                    self.assertEqual(actions(world), [])
                    self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))
                    if now >= 30:
                        world.st.update(is_day=True, time_of_day=23500)
                        state.set_status(world.status())

                with patch('mcagent.skills.night_shelter.time', SimpleNamespace(monotonic=lambda: now, sleep=sleep)):
                    records = drive(hold.skill, ex, state, max_steps=30)

                self.assertTrue(any(record['op'] == 'shelter_wait' for record in records))
                self.assertEqual(set(actions(world)), {('dig', p) for p in plugs})
                self.assertIsNone(state.get_sealed_shelter())

    def test_mine_wait_fallback_sets_dawn_wakeup(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        _, state, planner = self.seal(world)
        world.st.update(health=10, food=5)
        state.set_status(world.status())
        with patch.object(NightShelter, 'can_start', return_value=False):
            hold = planner.choose(state)
        self.assertIsNone(hold.skill)
        self.assertEqual(hold.idle_wake_on, 'day')

    def test_night_stair_keeps_plugs_and_tracks_route_back(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        world.blocks.update({(x, -43, z): 'deepslate' for x, z in ((-1, 0), (0, -1), (1, 0), (0, 1))})
        ex, state, planner = self.seal(world)
        root = (0, -40, 0)
        plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']
        world.st.update(health=10, food=18)
        state.set_status(world.status())
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual(state.pos[1], root[1] - 1)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))
        world.st.update(is_day=True, time_of_day=0)
        state.set_status(world.status())
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual(state.pos, [0.5, -40.0, 0.5])
        self.assertIsNone(state.get_sealed_shelter())

    def test_deep_mine_can_smelt_at_food_four_without_excavating(self):
        world = FurnaceMineWorld()
        pos = (0, -39, -1)
        world.blocks[pos] = 'furnace'
        ex, state, planner = self.seal(world)
        memo_for(state).record_station('furnace', pos)
        world.items['raw_iron'] = 2
        world.furnace_fuel[pos] = {'coal': 1}
        state.set_inventory(world.inventory())
        world.st.update(health=5, food=4)
        state.set_status(world.status())
        self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12))
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'smelt_shelter_iron')
        standing = state.pos
        drive(skill, ex, state)
        self.assertEqual(world.furnace_in[pos], {'raw_iron': 2})
        self.assertEqual(lease_book_for(state).get_lease(pos).expected_output, 'iron_ingot')
        self.assertEqual(actions(world), [])
        self.assertEqual(state.pos, standing)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_food_six_rechecks_plugs_before_using_the_furnace(self):
        world = FurnaceMineWorld()
        pos = (0, -39, -1)
        world.blocks[pos] = 'furnace'
        ex, state, planner = self.seal(world)
        memo_for(state).record_station('furnace', pos)
        world.items['raw_iron'] = 2
        world.furnace_fuel[pos] = {'coal': 1}
        state.set_inventory(world.inventory())
        world.st.update(health=12, food=6)
        state.set_status(world.status())
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'smelt_shelter_iron')
        plug = state.get_sealed_shelter()['exit_plan']['seal_cells'][0]
        world.blocks.pop(plug)

        with self.assertRaises(Replan):
            drive(skill, ex, state)

        self.assertNotIn(pos, world.furnace_in)
        self.assertTrue(state.get_sealed_shelter()['retreat'])

    def test_food_seven_can_craft_at_the_local_table_without_excavating(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        pos = (0, -39, -1)
        world.blocks[pos] = 'crafting_table'
        ex, state, planner = self.seal(world)
        state.set_sealed_shelter({**state.get_sealed_shelter(), 'work_stations': {'crafting_table': pos}})
        world.items.update(iron_ingot=11, bucket=2, shield=1)
        state.set_inventory(world.inventory())
        world.st.update(health=12, food=7)
        state.set_status(world.status())

        def craft_armor(world, *, item, count, **_):
            self.assertEqual((item, count), ('iron_helmet', 1))
            world.items['iron_ingot'] -= 5
            world.items[item] = 1
            return {'crafted': item, 'gained': 1, 'used_table': True}

        world.queue('craft', craft_armor)
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'craft_iron_gear')
        drive(skill, ex, state)
        self.assertEqual(state.count('iron_helmet'), 1)
        self.assertEqual(actions(world), [])

    def test_food_seven_cannot_set_up_a_workbench_if_the_local_table_disappears(self):
        world = MineWorld(y=-40, pick='iron_pickaxe')
        pos = (0, -39, -1)
        world.blocks[pos] = 'crafting_table'
        ex, state, planner = self.seal(world)
        state.set_sealed_shelter({**state.get_sealed_shelter(), 'work_stations': {'crafting_table': pos}})
        world.items.update(iron_ingot=11, bucket=2, shield=1, crafting_table=1)
        state.set_inventory(world.inventory())
        world.st.update(health=12, food=7)
        state.set_status(world.status())
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'craft_iron_gear')
        world.blocks[pos] = 'deepslate'

        with self.assertRaises(Replan):
            drive(skill, ex, state)

        self.assertEqual(actions(world), [])
        self.assertEqual(state.count('crafting_table'), 1)

    def portable_mine_furnace(self):
        world = FurnaceMineWorld()
        ex, state, _ = self.seal(world)
        planner = RulePlanner(ledger=())
        slot = (0, world.y, -1)
        info = state.get_sealed_shelter()
        slot_air = (slot, (0, world.y + 1, -1))
        info['work_air'] += slot_air
        info['mining_exhausted'] = True
        state.set_sealed_shelter(info)
        for cell in slot_air:
            del world.blocks[cell]
        world.items.update(raw_iron=2, coal=1, furnace=1)
        state.set_inventory(world.inventory())
        return world, ex, state, planner, slot

    def test_only_furnace_slot_overlapping_player_yields_to_shelter_wait(self):
        world, ex, state, planner, slot = self.portable_mine_furnace()
        world.st['pos'][2] = 0.3
        state.set_status(world.status())

        self.assertIsInstance(planner.choose(state).skill, NightShelter)
        self.assertEqual(actions(world), [])

        # A later observation with clearance must still allow the portable furnace.
        world.st['pos'][2] = 0.5
        state.set_status(world.status())
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'smelt_shelter_iron')
        book = lease_book_for(state)
        now = 0.0

        def finish_batch(_):
            nonlocal now
            now = book.get_lease(slot).ready_at
            world.furnace_in[slot].clear()
            world.furnace_fuel[slot].clear()
            world.furnace_out[slot] = {'iron_ingot': 2}

        with (
            patch.object(book, '_clock', lambda: now),
            patch('mcagent.skills.shelter_work.monotonic', lambda: now),
            patch('mcagent.skills.shelter_work.sleep', side_effect=finish_batch),
        ):
            drive(skill, ex, state)

        self.assertEqual(actions(world), [('place', slot), ('dig', slot)])
        self.assertEqual(state.count('iron_ingot'), 2)
        self.assertEqual(state.count('furnace'), 1)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_rejected_furnace_placement_waits_but_does_not_block_existing_furnace(self):
        world, ex, state, planner, slot = self.portable_mine_furnace()
        world.queue('place', ApiError('no_support'))
        with patch.object(voxel_cache_for(state), '_clock', return_value=0.0):
            skill = planner.choose(state).skill
            self.assertEqual(skill.name, 'smelt_shelter_iron')
            with self.assertRaises(EnvBlocked):
                drive(skill, ex, state)

            self.assertIsInstance(planner.choose(state).skill, NightShelter)
            self.assertEqual(actions(world), [('place', slot)])
            self.assertEqual(state.count('raw_iron'), 2)
            self.assertEqual(state.count('furnace'), 1)

            world.blocks[slot] = 'furnace'
            memo_for(state).record_station('furnace', slot)
            skill = planner.choose(state).skill
            self.assertEqual(skill.name, 'smelt_shelter_iron')
            drive(skill, ex, state)

        self.assertEqual(world.furnace_in[slot], {'raw_iron': 2})
        self.assertEqual(actions(world), [('place', slot)])

    def test_temporary_mine_furnace_does_not_use_reserved_exit_durability(self):
        for spare in (0, 1):
            with self.subTest(spare=spare):
                world = FurnaceMineWorld()
                ex, state, planner = self.seal(world)
                info = state.get_sealed_shelter()
                reserve = info['exit_pick_uses']
                world.pick_uses['stone_pickaxe'] = reserve + spare
                world.items['furnace'] = 1
                pos = (0, world.y, -1)
                del world.blocks[pos]
                info['work_air'] += (pos,)
                state.set_sealed_shelter(info)
                state.set_inventory(world.inventory())

                drive(temp_station(
                    ex, state, state.st, 'furnace', reuse=False, excavate=False,
                    available=lambda cell: cell == pos, work=lambda _: iter(()),
                ), ex)

                self.assertEqual(world.pick_uses['stone_pickaxe'], reserve)
                self.assertEqual(world.blocks.get(pos), None if spare else 'furnace')
                world.st.update(is_day=True, time_of_day=0)
                state.set_status(world.status())
                drive(planner.choose(state).skill, ex, state)
                self.assertTrue(all(p not in world.blocks for p in info['exit_plan']['seal_cells']))
                self.assertIsNone(state.get_sealed_shelter())

    def test_surface_pit_without_mine_still_waits(self):
        world = _ProductiveWorld(blocks=_rock_floor(), items={})
        _, state = world.cave()
        world.st.update(health=10, food=18)
        state.set_status({**world.status(), 'nearest_hostile': None})
        self.assertFalse(safe_for_night_work(state, state.st, clear_dist=12))
        self.assertIsInstance(RulePlanner().choose(state).skill, NightShelter)
