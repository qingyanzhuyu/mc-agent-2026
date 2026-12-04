"""Long iron trip regression scenarios with observed terrain and inventory."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills import iron
from mcagent.skills.furnace_lease import IronWindowDeferred, lease_book_for
from mcagent.skills.iron_trip import craft_trip_gear, dry_trip_status, trip_picks
from mcagent.skills.ore_ledger import mine_reachable_ores_and_record
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_iron import ProspectingWorld, view
from test_iron_stair_throttle_recovery import ProspectWorld


class TripWorld(ProspectingWorld):
    def __init__(self, *, items, y=40, views=None, uses=131, exposed_after=None):
        super().__init__(items=items, views=views, exposed_after=exposed_after)
        self.st['pos'] = [0.5, float(y), 0.5]
        self.blocks = {(x, y - 1, z): 'stone' for x in range(-2, 7) for z in range(-2, 4)}
        self.held = self.boots = None
        self.uses = uses
        self.air_reads = 0

    def status(self, *args, **kwargs):
        if self.air_reads:
            self.air_reads -= 1
            self.st.update(on_ground=False, pos=[0.5, 41.2, 0.5])
        elif not self.st['on_ground']:
            self.st.update(on_ground=True, pos=[0.5, 40.0, 0.5])
        return super().status(*args, **kwargs)

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        rows = []
        for row in inv['items']:
            name = row['name']
            if name.endswith('_pickaxe'):
                maximum = 131 if name == 'stone_pickaxe' else 250
                for i in range(row['count']):
                    life = self.uses if name == 'stone_pickaxe' and i == 0 else maximum
                    rows.append({**row, 'count': 1, 'durability': [life, maximum], 'slot': len(rows)})
            else:
                rows.append({**row, 'slot': len(rows)})
        inv['items'] = rows
        inv['held'] = next((row for row in rows if row['name'] == self.held), None)
        inv['armor'] = {'feet': {'name': self.boots} if self.boots else None}
        return inv

    def equip(self, item, slot='hand', *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == 'hand':
            self.held = item
        elif slot == 'feet':
            self.boots = item
        return result

    def craft(self, item, count=1, *, stop_on=None):
        recipes = {'iron_pickaxe': {'iron_ingot': 3, 'stick': 2}, 'iron_boots': {'iron_ingot': 4},
                   'stone_pickaxe': {'cobblestone': 3, 'stick': 2}, 'crafting_table': {'oak_planks': 4},
                   'oak_planks': {'oak_log': 1}, 'stick': {'oak_planks': 2}}
        if item not in recipes:
            return super().craft(item, count, stop_on=stop_on)
        if item.endswith(('_pickaxe', '_boots')):
            assert 'crafting_table' in self.blocks.values()
        self.calls.append(('craft', {'item': item}))
        for material, qty in recipes[item].items():
            self.items[material] -= qty * count
            assert self.items[material] >= 0, (item, material)
        gained = count * (4 if item in ('oak_planks', 'stick') else 1)
        self.items[item] = self.items.get(item, 0) + gained
        return {'crafted': item, 'gained': gained}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is not None:
            self._need(tool)
            self.held = tool
        name = self.blocks[tuple(pos)]
        if name == 'gold_ore':
            assert self.held == 'iron_pickaxe'
        if name == 'stone':
            assert self.held == 'stone_pickaxe' and not collect and self.uses > 0
            self.uses -= 1
        result = GridWorld.dig(self, pos, collect=False, stop_on=stop_on)
        if tool is not None:
            result["tool"] = tool
        if drop := {'coal_ore': 'coal', 'gold_ore': 'raw_gold', 'iron_ore': 'raw_iron'}.get(name):
            self.items[drop] = self.items.get(drop, 0) + 1
            result['gained'] = {drop: 1}
        return result


class OrePickupWorld(TripWorld):
    def __init__(self, ore, pickup, *, gained=None, fill_after_dig=None, failed_step=None):
        super().__init__(y=16, items={'stone_pickaxe': 1})
        self.blocks[ore] = 'iron_ore'
        self.pickup = pickup
        self.incidental = gained or {}
        self.fill_after_dig = fill_after_dig
        self.failed_step = failed_step
        self.drop = False
        self.drop_pos = None

    def dig(self, pos, collect=True, *, stop_on=None):
        assert not collect
        receipt = GridWorld.dig(self, pos, collect=False, stop_on=stop_on)
        self.drop = True
        if self.fill_after_dig is not None:
            self.blocks[tuple(pos)] = self.fill_after_dig
        self.items.update(self.incidental)
        return {**receipt, 'gained': self.incidental}

    def get_entities(self, *, radius, types):
        return {'entities': [{'id': 1, 'name': 'item', 'item': 'raw_ironx1', 'pos': self.drop_pos}]
                if self.drop and self.drop_pos is not None else []}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        cell = block_cell(pos)
        if cell == self.failed_step:
            raise ApiError('path_not_found')
        receipt = super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        if self.drop and cell == self.pickup:
            self.drop = False
            self.items['raw_iron'] = self.items.get('raw_iron', 0) + 1
        return receipt


class OreSweepPickupTests(unittest.TestCase):
    def sweep(self, world, ore):
        ex, state = world.session()
        start = tuple(state.pos)
        steps = drive(mine_reachable_ores_and_record(
            ex, state, blocks=[{'name': 'iron_ore', 'pos': ore}], allow_step=True, max_mine=1,
        ), ex)
        self.assertEqual(tuple(state.pos), start)
        self.assertEqual([tuple(step['pos']) for step in steps if step['op'] == 'dig'], [ore])
        return state.count('raw_iron'), steps

    def test_incidental_rock_does_not_mask_missing_iron(self):
        ore = (1, 16, 0)
        for item in ('andesite', 'coal'):
            with self.subTest(item=item):
                world = OrePickupWorld(ore, ore, gained={item: 1})
                raw, steps = self.sweep(world, ore)
                self.assertEqual(raw, 1)
                self.assertTrue(any(step.get('reason') == 'ore_sweep_pickup' for step in steps))

    def test_high_wall_ore_picks_up_from_dry_neighbor_not_the_shelf(self):
        for y in (17, 18):
            with self.subTest(y=y):
                ore, stance = (-1, y, 0), (0, 16, 0)
                world = OrePickupWorld(ore, stance)
                world.st['pos'] = [0.5, 16.0, 1.5]
                world.blocks[(-1, 16, 1)] = 'stone'
                for by in range(16, y):
                    world.blocks[(-1, by, 0)] = 'stone'
                raw, steps = self.sweep(world, ore)
                self.assertEqual(raw, 1)
                self.assertEqual([block_cell(s['pos']) for s in steps if s['op'] == 'move_to'],
                                 [stance, (0, 16, 1)])

    def test_high_ore_already_adjacent_allows_passive_pickup_delay(self):
        ore, stance = (-1, 17, 0), (0, 16, 0)
        world = OrePickupWorld(ore, stance)
        world.blocks[(-1, 16, 0)] = 'stone'
        with patch('mcagent.skills.ore_ledger.time.sleep', side_effect=lambda _: world.items.update(raw_iron=1)):
            raw, steps = self.sweep(world, ore)
        self.assertEqual(raw, 1)
        self.assertFalse(any(step['op'] == 'move_to' for step in steps))

    def test_fallback_follows_observed_drop_only_on_verified_dry_ground(self):
        landing = (1, 16, 1)
        for mode in ('no_site', 'missed_step', 'wet_ore', 'unsafe_route'):
            with self.subTest(mode=mode):
                # Flooding the ore must veto fallback even outside the origin's safety shell.
                ore = (2, 16, 0) if mode == 'wet_ore' else (1, 16, 0)
                world = OrePickupWorld(ore, landing, fill_after_dig='water' if mode == 'wet_ore' else None,
                                       failed_step=ore if mode == 'missed_step' else None)
                world.drop_pos = [1.5, 16.0, 1.5]
                if mode != 'missed_step':
                    world.blocks[(ore[0], 15, ore[2])] = 'air'
                if mode == 'unsafe_route':
                    for foot in ((0, 15, 1), (2, 15, 1), (1, 15, 2)):
                        world.blocks[foot] = 'air'
                raw, steps = self.sweep(world, ore)
                safe = mode in ('no_site', 'missed_step')
                self.assertEqual(raw, int(safe))
                self.assertEqual(any(s['op'] == 'move_to' and block_cell(s['pos']) == landing
                                     for s in steps), safe)
                if mode == 'missed_step':
                    self.assertEqual(sum(s.get('error_code') == 'path_not_found' for s in steps), 1)


class LongIronTripTests(unittest.TestCase):
    def setUp(self):
        zones = patch('mcagent.loop.starter_skills.PROTECTED_ZONES', [])
        zones.start()
        self.addCleanup(zones.stop)

    def test_y105_reaches_y16_with_backup_and_y95_without(self):
        class DeepWorld(ProspectWorld):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.uses = {"stone_pickaxe": 131, "diamond_pickaxe": 500}

            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for row in inv['items']:
                    if row['name'].endswith('_pickaxe'):
                        name = row['name']
                        row['durability'] = [self.uses[name], 131 if name == "stone_pickaxe" else 1561]
                inv['held'] = next(row for row in inv['items'] if row['name'] == self.st['held']['name'])
                return inv

            def equip(self, item, slot="hand", *, stop_on=None):
                result = super().equip(item, slot, stop_on=stop_on)
                self.st['held'] = {"name": item}
                return result

            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                used = tool or ("diamond_pickaxe" if self.items.get("diamond_pickaxe") else "stone_pickaxe")
                self.uses[used] -= 1
                self.st['held'] = {"name": used}
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                result["tool"] = used
                if result["dug"] == "iron_ore" and not collect:
                    self.items["raw_iron"] = self.items.get("raw_iron", 0) + 1
                    result["gained"] = {"raw_iron": 1}
                return result

        for spare in (True, False):
            with self.subTest(spare=spare):
                world = DeepWorld(start_y=105, length=89, ore=(89, 16, 1), exposed_by=(89, 16, 0))
                if spare:
                    world.items['diamond_pickaxe'] = 1
                    world.st['held'] = {'name': 'diamond_pickaxe'}
                world.blocks[world.ore] = 'iron_ore'
                ex, state = world.session()
                skill = iron.SmeltIron(count=12)
                flow = skill._prospect(ex, state, iron._OreExclusions(), in_reach_only=True, checked_wide_shallow=True)
                if spare:
                    drive(flow, ex, max_steps=1000)
                    self.assertEqual(world.st['pos'][1], 16)
                    self.assertEqual(state.count("raw_iron"), 1)
                    self.assertEqual(world.uses["stone_pickaxe"], 17)
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(flow, ex, max_steps=1000)
                    self.assertEqual(world.st['pos'][1], 95)

    def test_canopy_moves_to_dry_rock_or_yields_to_cooldown_without_digging(self):
        for accessible in (True, False):
            with self.subTest(accessible=accessible):
                world = TripWorld(y=115, items={'stone_pickaxe': 1, 'furnace': 1})
                world.blocks = {(0, 114, 0): 'oak_leaves'}
                if accessible:
                    world.blocks.update({(2, 104, 0): 'stone', (3, 103, 0): 'stone'})
                ex, state = world.session()
                skill = iron.SmeltIron(count=12)
                if accessible:
                    drive(skill._prepare_trip_entry(ex, state), ex)
                    self.assertEqual(state.pos, [2.5, 105.0, 0.5])
                    self.assertEqual(ex.acts, ['move_to'])
                else:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(skill, ex, state)
                    self.assertEqual(blocked.exception.missing_predicate, 'dry_ground')
                    self.assertEqual(ex.acts, [])

    def test_trip_accepts_covered_grass_after_precise_surface_relocation(self):
        class SurfaceWorld(TripWorld):
            def move_to(self, *args, pos=None, rng=1, **kwargs):
                if rng == 1:
                    pos = [1.5, 75.0, 0.5]  # Standable neighbor with no supported cut.
                return super().move_to(*args, pos=pos, rng=rng, **kwargs)

        for feet, head in (('leaf_litter', 'air'), ('short_grass', 'air'), ('tall_grass', 'tall_grass')):
            with self.subTest(feet=feet, head=head):
                world = SurfaceWorld(y=75, items={'stone_pickaxe': 1, 'furnace': 1})
                world.st.update(dimension='overworld', biome='birch_forest')
                world.blocks = {(0, 74, 0): 'birch_leaves', (1, 74, 0): 'grass_block',
                                (2, 74, 0): 'grass_block', (2, 75, 0): feet, (2, 76, 0): head,
                                (3, 73, 0): 'dirt'}
                ex, state = world.session()
                skill = iron.SmeltIron(count=12)

                def enter_and_check_cut():
                    entry = yield from skill._prepare_trip_entry(ex, state)
                    self.assertEqual(entry['pos'], [2.5, 75.0, 0.5])
                    skill._begin_trip(ex, state, entry)
                    # The covered entry also supplies a verified exit for a one-pick trip.
                    yield from skill._trip_guard(ex, state, cuts=1, descending=True, prepare=False)

                drive(enter_and_check_cut(), ex)
                self.assertEqual(ex.acts, ['move_to', 'move_to'])

    def test_trip_rejects_waterlogged_passable_cover(self):
        for y, waterlogged in ((75, True), (76, 'true')):
            with self.subTest(y=y, waterlogged=waterlogged):
                world = TripWorld(y=75, items={'stone_pickaxe': 1, 'furnace': 1})
                world.blocks = {(0, 74, 0): 'grass_block', (0, y, 0): 'glow_lichen'}
                get_block = world.get_block

                def observe(pos):
                    block = get_block(pos)
                    if tuple(pos) == (0, y, 0):
                        block['properties'] = {'waterlogged': waterlogged}
                    return block

                world.get_block = observe
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(iron.SmeltIron(count=12)._prepare_trip_entry(ex, state), ex)
                self.assertEqual(blocked.exception.missing_predicate, 'dry_ground')
                self.assertEqual(ex.acts, [])

    def test_unknown_deep_return_reserves_three_cuts_per_level(self):
        world = TripWorld(items={'stone_pickaxe': 1})
        ex, state = world.session()
        memo_for(state).set_mine_shaft((-65, 105, 0), dimension='overworld',
                                     lowest_y=40, lowest_pos=(0, 40, 0), heading=(1, 0))
        skill = iron.SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        with self.assertRaisesRegex(EnvBlocked, '返程耐久'):
            drive(skill._trip_guard(ex, state, cuts=1), ex)
        self.assertEqual(ex.acts, [])

    def test_verified_niche_allows_49_or_60_use_pick_to_fund_its_replacement(self):
        for y, uses in ((76, 49), (79, 60)):
            with self.subTest(y=y, uses=uses):
                world = TripWorld(y=y, uses=uses, items={'stone_pickaxe': 1, 'cobblestone': 3,
                                                        'oak_log': 7, 'stick': 3})
                world.blocks = {(0, y - 1, 0): 'stone', (1, y - 1, 0): 'stone'}
                target = (1, y, 0)
                world.blocks.update(dict.fromkeys((target, (1, y + 1, 0), (2, y, 0), (1, y, -1), (1, y, 1)), 'stone'))
                ex, state = world.session()
                drive(craft_trip_gear(ex, state, 'stone_pickaxe', reserve=110), ex)
                self.assertEqual(ex.acts, ['equip', 'dig', 'craft', 'craft', 'place', 'craft', 'equip'])
                self.assertEqual(world.blocks[target], 'crafting_table')
                self.assertEqual(trip_picks(state, item='stone_pickaxe'), (uses - 1, 131))
                self.assertEqual(world.held, 'stone_pickaxe')

    def test_y69_without_table_site_does_not_spend_planks_or_sticks(self):
        items = {'stone_pickaxe': 1, 'cobblestone': 3, 'oak_planks': 5, 'stick': 3}
        world = TripWorld(y=69, uses=4, items=items)
        world.blocks = {(0, 68, 0): 'stone'}
        ex, state = world.session()
        drive(craft_trip_gear(ex, state, 'stone_pickaxe', reserve=17), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.items, items)

    def test_fragile_surface_trip_can_open_a_stair_after_recovering_above_six_hp(self):
        world = TripWorld(y=64, items={'stone_pickaxe': 1, 'coal': 1, 'furnace': 1},
                          views=[view(), view(output=1), view()])
        roof, ore = (1, 65, 0), (1, 63, 0)
        world.blocks = {(0, 63, 0): 'stone', (1, 62, 0): 'stone', ore: 'iron_ore',
                        (1, 64, 0): 'stone', roof: 'stone', (-1, 64, 0): 'furnace'}
        world.st.update(health=4.3, food=5)
        ex, state = world.session()
        self.assertIn('暂缓下矿寻铁', iron.SmeltIron.blocked(state))
        world.st['health'] = 7.0
        state.set_status(world.status())
        find_blocks = world.find_blocks

        def exposed_only(*args, **kwargs):
            found = find_blocks(*args, **kwargs)
            if roof in world.blocks:
                found['blocks'] = [b for b in found['blocks'] if tuple(b['pos']) != ore]
            return found

        with patch.object(world, 'find_blocks', side_effect=exposed_only):
            steps = drive(iron.SmeltIron(count=12), ex, state)

        self.assertTrue(any(s['op'] == 'move_to' and s['pos'] == [1.5, 63.0, 0.5] for s in steps))
        self.assertNotIn(ore, world.blocks)
        self.assertEqual(state.count('iron_ingot'), 1)

    def test_trip_blocked_by_water_at_first_stair_marks_chunk_without_retreat(self):
        world = TripWorld(y=64, items={'stone_pickaxe': 1, 'furnace': 1})
        world.blocks = {(x, y, z): 'stone' if y == 63 else 'water'
                        for x in range(-1, 2) for z in range(-1, 2) for y in range(60, 64)}
        ex, state = world.session()

        for reason in ('探矿遇水矿洞', '已探明存在水矿洞'):
            with self.assertRaisesRegex(EnvBlocked, reason) as blocked:
                drive(iron.SmeltIron(count=12, async_lease=True), ex, state)
            self.assertEqual(blocked.exception.wake_on, 'chunk_moved')
            self.assertEqual(blocked.exception.missing_predicate, 'dry_iron_shaft')
        self.assertEqual(ex.acts, [])

    def test_trip_blocked_by_water_after_dry_stair_preserves_retreat(self):
        world = TripWorld(y=64, items={'stone_pickaxe': 1, 'furnace': 1})
        world.blocks[(1, 62, 0)] = 'stone'
        world.blocks[(2, 61, 0)] = 'water'
        ex, state = world.session()

        with self.assertRaisesRegex(EnvBlocked, '下一阶未证实干路') as blocked:
            drive(iron.SmeltIron(count=12, async_lease=True), ex, state)
        self.assertEqual(blocked.exception.wake_on, 'cooldown')
        self.assertEqual(block_cell(state.pos), (1, 63, 0))
        self.assertFalse(iron._flooded_chunks_for(world, 'overworld'))

    def test_trip_worksite_distinguishes_vertical_gap_nearby_threat_and_wet_footing(self):
        world = TripWorld(y=33, items={})
        ex, state = world.session()
        skill = iron.SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        for x, y, distance, blocked in ((1.7, 26, 7.1, False), (5.6, 37, 6.5, False),
                                        (5.7, 36.9, 6.5, True), (7.0, 33, 6.5, True)):
            with self.subTest(y=y):
                world.st['nearest_hostile'] = {'name': 'creeper', 'pos': [x, y, 0.5], 'dist': distance}
                self.assertEqual(dry_trip_status(world.status()), not blocked)
                if blocked:
                    with self.assertRaisesRegex(iron._TripRetreat, '近敌威胁'):
                        skill._trip_site(ex, state)
                else:
                    self.assertEqual(skill._trip_site(ex, state)['pos'], [0.5, 33.0, 0.5])

        world.st['nearest_hostile'] = {'name': 'creeper', 'pos': [1.7, 26, 0.5], 'dist': 7.1}
        state.drain(world)  # Establish the event cursor before injecting a live hurt event.
        with patch.object(world, 'events', return_value={'last_seq': 1, 'events': [
            {'seq': 1, 'type': 'hurt', 'source': 'mob_attack', 'health': 18},
        ]}):
            state.drain(world)
        with self.assertRaisesRegex(iron._TripRetreat, '近敌威胁'):
            skill._trip_site(ex, state)
        state.clear_recent_hurt()
        world.st['in_water'] = True
        with self.assertRaisesRegex(iron._TripRetreat, '未确认干燥井下作业站位'):
            skill._trip_site(ex, state)

    def test_trip_furnace_no_window_defers_without_loading_materials(self):
        furnace = (1, 33, 0)
        world = TripWorld(y=33, items={'raw_iron': 4, 'coal': 1})
        world.blocks[furnace] = 'furnace'
        ex, state = world.session()
        skill = iron.SmeltIron(count=12)
        skill._begin_trip(ex, state, state.st)
        with patch.object(world, 'window_view', side_effect=ApiError(
            'no_window', 'furnace did not open a GUI',
        )) as opens, self.assertRaises(IronWindowDeferred):
            drive(skill.start_smelt_lease(ex, state, count=4), ex)

        opens.assert_called_once()
        book = lease_book_for(state)
        self.assertEqual(book.unleased_iron_window_retry_mode(
            furnace, block_cell(state.pos), scope=state.world_scope(),
        ), 'deferred')
        self.assertEqual(book.active_leases(), [])
        self.assertNotIn('window/act', ex.acts)
        self.assertEqual((state.count('raw_iron'), state.count('coal')), (4, 1))

    def test_trip_furnace_checks_positionless_status_after_loading_raw_iron(self):
        for mob_pos, distance, fuel_loaded in (([2.1, 26, 0.5], 7.2, True),
                                               ([7.0, 33, 0.5], 6.5, False), (None, 7.2, False)):
            with self.subTest(mob_pos=mob_pos):
                world = TripWorld(y=33, items={'raw_iron': 4, 'coal': 1}, views=[view()])
                world.blocks[(1, 33, 0)] = 'furnace'
                hostile = {'id': 17, 'name': 'creeper', 'dist': distance}
                window_act = world.window_act

                def report_hostile_after_input(target, ops, *, stop_on=None):
                    result = window_act(target, ops, stop_on=stop_on)
                    if ops[0].get('to') == 'input':
                        world.st['nearest_hostile'] = hostile
                    return result

                ex, state = world.session()
                skill = iron.SmeltIron(count=12)
                skill._begin_trip(ex, state, state.st)
                rows = [{**hostile, 'pos': mob_pos, 'type': 'hostile'}] if mob_pos is not None else []
                with patch.object(world, 'window_act', side_effect=report_hostile_after_input), \
                        patch.object(world, 'get_entities', return_value={'entities': rows}, create=True):
                    flow = skill.start_smelt_lease(ex, state, count=4)
                    if fuel_loaded:
                        drive(flow, ex)
                    else:
                        with self.assertRaisesRegex(iron._TripRetreat, '近敌威胁'):
                            drive(flow, ex)
                puts = [call['ops'][0]['item'] for name, call in world.calls if name == 'window_act']
                self.assertEqual(puts, ['raw_iron', 'coal'] if fuel_loaded else ['raw_iron'])
                self.assertEqual(state.count('coal'), 0 if fuel_loaded else 1)

    def test_long_trip_guard_stops_on_hostile_recent_hurt_or_deadline(self):
        for cause, reason in (('hostile', '敌怪'), ('hurt', '受伤'), ('deadline', '时间边界')):
            with self.subTest(cause=cause):
                world = TripWorld(y=64, items={'stone_pickaxe': 1})
                world.st['health'] = 4.3
                ex, state = world.session()
                skill = iron.SmeltIron(count=12)
                with patch('mcagent.skills.iron.time.monotonic', return_value=100.) as clock:
                    skill._begin_trip(ex, state, state.st)
                    if cause == 'hostile':
                        world.st['nearest_hostile'] = {'name': 'zombie', 'dist': 12.0}
                    elif cause == 'hurt':
                        state.drain(world)
                        with patch.object(world, 'events', return_value={'last_seq': 1, 'events': [
                            {'seq': 1, 'type': 'hurt', 'source': 'mob_attack', 'health': 4.3},
                        ]}):
                            state.drain(world)
                        clock.return_value += 4.0
                    else:
                        clock.return_value += iron.TRIP_MINING_SECONDS
                    with self.assertRaisesRegex(iron._TripRetreat, reason):
                        drive(skill._trip_guard(ex, state, cuts=3, descending=True), ex)
                self.assertEqual(ex.acts, [])

    def test_non_mineable_support_uses_exposed_ore_or_smelts_carried_input(self):
        for carried in (0, 1):
            with self.subTest(carried=carried):
                world = TripWorld(y=64, items={'stone_pickaxe': 1, 'coal': 1, 'raw_iron': carried,
                                              'furnace': 1}, views=[view(), view(output=1), view()])
                ore = (1, 64, 0)
                furnace = (0, 64, -1)
                world.blocks = {(0, 63, 0): 'oak_leaves', ore: 'iron_ore',
                                (0, 62, 0): 'iron_ore', furnace: 'furnace'}
                ex, state = world.session()
                memo_for(state).record_station('furnace', furnace, scope='camp')

                steps = drive(iron.SmeltIron(count=12), ex, state)

                self.assertEqual([tuple(s['pos']) for s in steps if s['op'] == 'dig'], [] if carried else [ore])
                self.assertNotIn('move_to', ex.acts)
                self.assertEqual(state.count('iron_ingot'), 1)

    def test_prospect_bounds_blocked_branches_at_y17_but_does_not_exhaust_y40(self):
        for count, start_y, length, end_y, branches in (
            (12, 17, 0, 17, {'17': 2}),
            (3, 17, 0, 17, {'17': 2}),
            (3, 50, 12, 40, {}),
        ):
            with self.subTest(count=count, end_y=end_y):
                if length:
                    world = ProspectWorld(start_y=start_y, length=length, ore=(0, 0, 0),
                                          exposed_by=(0, start_y - 1, 0))
                else:
                    world = TripWorld(y=start_y, items={'stone_pickaxe': 1})
                    world.blocks = {(0, start_y - 1, 0): 'stone'}
                ex, state = world.session()
                flow = iron.SmeltIron(count=count)._prospect(ex, state, iron._OreExclusions(),
                                                            in_reach_only=True, checked_wide_shallow=True)
                with self.assertRaises(EnvBlocked):
                    drive(flow, ex)
                self.assertEqual(state.pos[1], end_y)
                self.assertEqual(memo_for(state).get_mine_shaft()['branch_index'], branches)
                self.assertFalse(iron._exhausted_shafts_for(world, 'overworld'))

    def test_short_trip_switches_to_horizontal_search_at_y16(self):
        world = ProspectWorld(start_y=24, length=12, ore=(0, 0, 0), exposed_by=(0, 23, 0))
        ex, state = world.session()
        flow = iron.SmeltIron()._prospect(ex, state, iron._OreExclusions(),
                                         in_reach_only=True, checked_wide_shallow=True)
        with self.assertRaises(EnvBlocked):
            drive(flow, ex)
        self.assertEqual(state.pos[1], 16)

    def test_retreat_smelted_stashed_raw_iron_before_leaving(self):
        world = TripWorld(y=64, items={'raw_iron': 1, 'stone_pickaxe': 1, 'coal': 1},
                          views=[view(), view(output=1), view()])
        world.blocks[(-1, 64, 0)] = 'furnace'
        world.st['health'] = 4.3
        ex, state = world.session()
        # The hostile appears after the dispatch snapshot but before the first mining worksite check.
        world.st['nearest_hostile'] = {'name': 'zombie', 'dist': 12.0}
        steps = drive(iron.SmeltIron(count=12), ex, state)
        self.assertEqual(state.count('iron_ingot'), 1)
        self.assertEqual(state.count('raw_iron'), 0)
        self.assertNotIn('dig', ex.acts)
        self.assertTrue(any(s['op'] == 'iron_trip_stop' and '敌怪' in s['reason'] for s in steps))

    def test_settles_then_mines_during_smelting_and_reharvests_with_iron_pick(self):
        world = TripWorld(items={'stone_pickaxe': 1, 'raw_iron': 7, 'coal': 2, 'stick': 2, 'furnace': 1,
                                'shield': 1, 'bucket': 2, 'iron_helmet': 1},
                          views=[view(), view(output=7), view(), view(output=5), view()])
        world.air_reads = 3
        world.st['health'] = 8.0
        gold = (1, 40, 0)
        world.blocks.update({gold: 'gold_ore', (0, 43, 0): 'stone',
                             (-1, 40, 0): 'furnace', (0, 40, -1): 'crafting_table'})
        vein = [(x, 40, 1) for x in range(1, 6)]
        world.blocks.update(dict.fromkeys(vein, 'iron_ore'))
        ex, state = world.session()
        steps = drive(iron.SmeltIron(count=12), ex, state)
        start = next(i for i, step in enumerate(steps) if step['op'] == 'smelt_lease_started')
        dig = next(i for i, step in enumerate(steps) if step['op'] == 'dig' and tuple(step['pos']) in vein)
        self.assertLess(start, dig)
        self.assertEqual(world.held, 'iron_pickaxe')
        self.assertEqual(world.boots, 'iron_boots')
        self.assertEqual(state.count('raw_gold'), 1)
        self.assertEqual(state.count('iron_ingot'), 5)
        self.assertEqual(state.count('raw_iron'), 0)

    def test_first_four_ore_are_loaded_before_finishing_the_vein(self):
        world = TripWorld(items={'stone_pickaxe': 1, 'iron_ingot': 3, 'coal': 2, 'furnace': 1},
                          views=[view(), view(output=4), view(), view(output=8), view()])
        world.blocks[(-1, 40, 0)] = 'furnace'
        vein = {(x, 40, z) for x in range(1, 5) for z in (1, 2, 3)}
        world.blocks.update(dict.fromkeys(vein, 'iron_ore'))
        ex, state = world.session()
        steps = drive(iron.SmeltIron(count=12), ex, state)
        start = next(i for i, step in enumerate(steps) if step['op'] == 'smelt_lease_started')
        cuts = [i for i, step in enumerate(steps) if step['op'] == 'dig' and tuple(step['pos']) in vein]
        self.assertEqual(len(cuts), 12)
        self.assertLess(cuts[3], start)
        self.assertLess(start, cuts[4])
        self.assertEqual(state.count('iron_ingot'), 15)
        self.assertEqual(state.count('raw_iron'), 0)

    def test_high_trip_loads_the_first_three_ore_or_finishes_the_pick_deficit(self):
        for stair, existing_ingots in ((False, 0), (True, 0), (True, 2)):
            with self.subTest(stair=stair, existing_ingots=existing_ingots):
                x, y = (1, 108) if stair else (9, 109)
                vein = {(x + dx, y, z) for dx in range(1, 5) for z in (1, 2, 3)}
                cover = (1, 108, 0)
                items = {'stone_pickaxe': 1, 'coal': 3, 'furnace': 1}
                if existing_ingots:
                    items['iron_ingot'] = existing_ingots
                outputs = [view(), view(output=1), view()] if existing_ingots else [
                    view(), view(output=3), view(), view(output=9),
                ]
                world = TripWorld(items=items, y=109, views=outputs,
                                  exposed_after=dict.fromkeys(vein, cover) if stair else None)
                furnace = (1, 108, -1) if stair else (-1, 109, 0)
                if stair:
                    # A one-step cut leads from the surface floor to a dry shelf.
                    world.blocks = {(bx + 1, by - 1, bz): name for (bx, by, bz), name in world.blocks.items()}
                    world.blocks.update(dict.fromkeys(((0, 108, 0), cover, (1, 109, 0), (1, 110, 0)), 'stone'))
                else:
                    world.blocks.update(dict.fromkeys(
                        ((bx, 108, bz) for bx in range(7, 15) for bz in range(-2, 4)), 'stone',
                    ))
                world.blocks[furnace] = 'furnace'
                world.blocks.update(dict.fromkeys(vein, 'iron_ore'))
                ex, state = world.session()

                drive(iron.SmeltIron(count=12), ex, state)

                cuts = [i for i, (op, args) in enumerate(world.calls)
                        if op == 'dig' and tuple(args['pos']) in vein]
                loads = [(i, action['count']) for i, (op, args) in enumerate(world.calls)
                         if op == 'window_act' for action in args['ops']
                         if action['op'] == 'put' and action['to'] == 'input' and action['item'] == 'raw_iron']
                if existing_ingots:
                    self.assertEqual(len(cuts), 1)
                    self.assertEqual([count for _, count in loads], [1])
                    self.assertLess(cuts[0], loads[0][0])
                    self.assertFalse(lease_book_for(state).active_leases())
                else:
                    self.assertEqual(len(cuts), 12)
                    self.assertEqual([count for _, count in loads], [3, 9])
                    first_load = loads[0][0]
                    self.assertLess(cuts[2], first_load)
                    self.assertLess(first_load, cuts[3])
                if stair:
                    opened = next(i for i, (op, args) in enumerate(world.calls)
                                  if op == 'dig' and tuple(args['pos']) == cover)
                    landed = next(i for i, (op, args) in enumerate(world.calls)
                                  if op == 'move_to' and args['pos'] == [1.5, 108.0, 0.5])
                    self.assertLess(opened, landed)
                    self.assertLess(landed, cuts[0])
                self.assertEqual(state.count('iron_ingot'), 3 if existing_ingots else 12)
                self.assertEqual(state.count('raw_iron'), 0)
