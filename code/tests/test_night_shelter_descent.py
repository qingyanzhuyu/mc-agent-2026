"""Night work starts from the actual seal, not from a previously recorded shaft."""
import unittest
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import mcagent.skills.night_mine_entry as night_mine_entry
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mining import MineStepUnsafe
from mcagent.skills.night_mine_entry import NightShelterDescent
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
import test_night_sealed_mining as sealed_mining
from test_underground_night import MineWorld


class NightShelterDescentTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def room(self, **kwargs):
        return sealed_mining.NightCheckMiningPolicyTests._sealed_room(self, **kwargs)

    def uncertain_stair_room(self):
        world = MineWorld(y=17, cobble=2)
        root = (0, 17, 0)
        seals = ((-1, 17, 0), (-1, 18, 0))
        for x, z in ((1, 0), (2, 0)):
            for y in (17, 18):
                world.blocks[x, y, z] = 'stone'
        world.blocks.update(dict.fromkeys(seals, 'cobblestone'))
        world.blocks[(2, 17, 0)] = 'bedrock'
        world.items['stone_sword'] = 1
        ex, state = world.session()
        state.set_sealed_shelter({
            'kind': 'alcove', 'dim': 'overworld', 'pos': root, 'cap': seals[-1], 'entrance': (-2, 17, 0),
            'exit_cells': ((-2, 17, 0),), 'exit_plan': {'mode': 'alcove', 'seal_cells': seals},
            'entered_at': float('inf'),
        })
        get_block = world.get_block

        def incomplete_read(pos):
            if tuple(pos) in ((1, 17, 1), (0, 17, -2)):
                return {}
            block = get_block(pos)
            return {**block, 'diggable': block['name'] not in ('air', 'cave_air', 'void_air', 'bedrock')}

        reads = patch.object(world, 'get_block', side_effect=incomplete_read)
        reads.start()
        self.addCleanup(reads.stop)
        return world, ex, state

    def test_uncertain_stair_digs_rock_without_requiring_a_diggable_wall(self):
        world, ex, state = self.uncertain_stair_room()
        world.blocks[(1, 18, 0)] = 'deepslate'
        world.blocks[(1, 17, 0)] = 'dirt'
        original = state.get_sealed_shelter()

        work = RulePlanner().choose(state).skill
        self.assertIsInstance(work, NightShelterDescent)
        drive(work, ex, state)

        self.assertEqual(world.dug_with, [
            ((1, 18, 0), 'deepslate', False, 'stone_pickaxe'),
            ((1, 17, 0), 'dirt', False, 'stone_pickaxe'),
            ((1, 16, 0), 'stone', False, 'stone_pickaxe'),
        ])
        self.assertEqual(block_cell(state.pos), (1, 16, 0))
        self.assertEqual(state.get_sealed_shelter()['mine_cells'][(1, 16, 0)], (0, 17, 0))
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertTrue(all(world.blocks[cell] == 'cobblestone' for cell in original['exit_plan']['seal_cells']))

    def test_uncertain_stair_skips_lava_and_digs_another_direction(self):
        world, ex, state = self.uncertain_stair_room()
        world.blocks[(1, 15, 0)] = 'lava'

        drive(NightShelterDescent(), ex, state)

        self.assertEqual([row[0] for row in world.dug_with], [(0, 18, 1), (0, 17, 1), (0, 16, 1)])
        self.assertEqual(block_cell(state.pos), (0, 16, 1))
        self.assertEqual(world.blocks[(1, 15, 0)], 'lava')

    def test_uncertain_stair_reseals_newly_observed_lava_before_second_cut(self):
        world, ex, state = self.uncertain_stair_room()
        dig = world.dig
        first_cut, seam = (1, 18, 0), (2, 18, 0)

        def expose_lava(pos, *args, **kwargs):
            result = dig(pos, *args, **kwargs)
            if tuple(pos) == first_cut:
                world.blocks[seam] = 'lava'
            return result

        with patch.object(world, 'dig', side_effect=expose_lava):
            drive(NightShelterDescent(), ex, state)

        self.assertEqual(ex.acts, ['dig', 'place'])
        self.assertEqual(world.blocks[first_cut], 'cobblestone')
        self.assertEqual(block_cell(state.pos), (0, 17, 0))
        self.assertIn(first_cut, state.get_sealed_shelter()['breach_plugs'])

    def test_uncertain_stair_refuses_lava_foreign_air_and_void(self):
        world, ex, state = self.uncertain_stair_room()
        world.blocks.update({(1, 15, 0): 'lava', (0, 18, 2): 'cave_air', (0, 15, -1): 'void_air'})
        original = state.get_sealed_shelter()

        with self.assertRaises(EnvBlocked):
            drive(NightShelterDescent(), ex, state)

        self.assertEqual(ex.acts, [])
        self.assertEqual(state.get_sealed_shelter(), original)

    def deep_alcove(self):
        world = MineWorld(y=26, cobble=2)
        world.blocks.update({
            (x, y, z): 'stone' for x in range(-3, 14) for z in range(-14, 14) for y in range(14, 30)
        })
        for x in (-2, 0):
            for y in (26, 27):
                del world.blocks[x, y, 0]
        world.items.update(stone_sword=1)
        world.st.update(is_day=False, time_of_day=15000)
        ex, state = world.session()
        plugs = ((-1, 26, 0), (-1, 27, 0))
        world.blocks.update(dict.fromkeys(plugs, 'cobblestone'))
        state.set_sealed_shelter({
            'kind': 'alcove', 'dim': 'overworld', 'pos': state.pos, 'cap': plugs[-1], 'entrance': (-2, 26, 0),
            'exit_cells': ((-2, 26, 0),), 'exit_plan': {'mode': 'alcove', 'seal_cells': plugs},
            'entered_at': float('inf'),
        })
        return world, ex, state, plugs

    def test_one_descent_reaches_y16_and_reopens_original_exit_at_dawn(self):
        world, ex, state, plugs = self.deep_alcove()
        planner = RulePlanner()
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'night_shelter_descent')
        drive(skill, ex, state)
        self.assertEqual(state.pos[1], 16)
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))
        self.assertEqual(planner.choose(state).skill.name, 'smelt_iron')

        world.st.update(is_day=True, time_of_day=0)
        state.set_status(world.status())
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual(block_cell(state.pos), (-2, 26, 0))
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual([row[0] for row in world.dug_with[-2:]], list(reversed(plugs)))

    def test_descent_starts_no_new_stair_after_budget_expires(self):
        world, ex, state, plugs = self.deep_alcove()
        now = monotonic()
        move_to = world.move_to

        def advance_clock(*args, **kwargs):
            nonlocal now
            result = move_to(*args, **kwargs)
            now += 10
            return result

        with (
            patch.object(night_mine_entry, 'monotonic', lambda: now),
            patch('mcagent.skills.mine_shelter.monotonic', lambda: now),
            patch.object(world, 'move_to', side_effect=advance_clock),
        ):
            drive(NightShelterDescent(), ex, state)

        self.assertEqual(state.pos[1], 17)
        self.assertEqual(min(pos[1] for pos, *_ in world.dug_with), 17)
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in plugs))

    def test_safe_pit_without_shaft_or_furnace_lowers_covered_stair(self):
        world, ex, state = self.room(items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2})
        world.st.update(health=9.0, food=14)
        state.set_status(world.status())
        info = state.get_sealed_shelter()
        state.set_sealed_shelter({**info, 'entered_at': float('inf')})  # Fresh seal; stone stock work is delayed.
        self.assertIsNone(memo_for(state).get_mine_shaft())
        planner = RulePlanner()
        work = planner.choose(state).skill
        self.assertEqual(work.name, 'night_shelter_descent')
        self.assertTrue(NightShelterDescent._ready(state, state.st, state.get_sealed_shelter()))
        drive(work, ex, state)
        here = block_cell(state.pos)
        seal = state.get_sealed_shelter()
        self.assertEqual(here[1], 16)
        self.assertIn(here, seal['mine_cells'])
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(planner.choose(state).skill.name, 'smelt_iron')
        self.assertTrue(all(world.get_block(p)['name'] == 'cobblestone' for p in info['exit_plan']['seal_cells']))

    def test_descent_food_floor_depends_on_edible_supplies(self):
        for food, has_food, ready in ((7, False, False), (8, False, True), (9, True, False), (10, True, True)):
            with self.subTest(food=food, has_food=has_food):
                items = {'stone_pickaxe': 1, 'cobblestone': 2}
                if has_food:
                    items['bread'] = 1
                world, _, state = self.room(items=items, health=8.0)
                world.st['food'] = food
                state.set_status(world.status())
                self.assertEqual(NightShelterDescent._ready(state, state.st, state.get_sealed_shelter()), ready)

    def test_wait_rechecks_at_fifteen_seconds_when_health_recovers(self):
        world, ex, state = self.room(
            items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2}, health=7,
        )
        started = now = monotonic()
        state.set_sealed_shelter({**state.get_sealed_shelter(), 'entered_at': now})
        planner = RulePlanner()
        wait = planner.choose(state).skill
        self.assertEqual(wait.name, 'night_shelter')

        def sleep(seconds):
            nonlocal now
            now += seconds
            if now >= started + 10:
                world.st['health'] = 20

        clock = SimpleNamespace(monotonic=lambda: now, sleep=sleep)
        with patch('mcagent.skills.night_shelter.time', clock):
            records = drive(wait, ex, state, max_steps=20)
        self.assertAlmostEqual(now, started + 15)
        self.assertTrue(all(row['op'] == 'shelter_wait' for row in records))
        self.assertEqual(planner.choose(state).skill.name, 'night_shelter_descent')
        self.assertEqual(ex.acts, [])

    def test_no_safe_downward_cell_keeps_original_seal(self):
        world, ex, state = self.room(items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2})
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            world.overrides[dx, 62, dz] = 'water' if dx else 'cave_air'
            # C-1522: a sealed lateral pocket is now a legal fallback; block it too so this
            # case still proves that a fully blocked pit keeps its original seal. The
            # alcove's own seal wall at (-1, 64/65) must stay intact.
            if (dx, dz) != (-1, 0):
                world.overrides[dx, 64, dz] = 'water'
                world.overrides[dx, 65, dz] = 'water'
        info = {**state.get_sealed_shelter(), 'entered_at': float('inf')}
        state.set_sealed_shelter(info)
        work = RulePlanner().choose(state).skill
        with self.assertRaises(EnvBlocked):
            drive(work, ex, state)
        self.assertEqual(world.dug, [])
        self.assertEqual(state.get_sealed_shelter(), info)

    def test_stair_cut_reseals_a_new_opening_before_stepping(self):
        world, ex, state = self.room(items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2})
        info = {**state.get_sealed_shelter(), 'entered_at': monotonic()}
        state.set_sealed_shelter(info)
        original_dig = world.dig

        def roof_breaks(pos, **kwargs):
            result = original_dig(pos, **kwargs)
            x, y, z = pos
            world.overrides[x, y + 1, z] = 'cave_air'
            return result

        with patch.object(world, 'dig', side_effect=roof_breaks):
            drive(RulePlanner().choose(state).skill, ex, state)
        cut, = world.dug
        self.assertEqual(world.placed, [('cobblestone', cut)])
        self.assertNotIn('move_to', ex.acts)
        self.assertEqual(state.count('cobblestone'), 1)
        self.assertTrue(all(world.get_block(p)['name'] == 'cobblestone' for p in info['exit_plan']['seal_cells']))

    def test_pit_waits_if_health_hostile_or_seal_stock_blocks_work(self):
        for health, hostile, blocks in ((7, None, 2), (9, {'name': 'zombie', 'dist': 2}, 2), (20, None, 1)):
            with self.subTest(health=health, hostile=hostile, blocks=blocks):
                _, _, state = self.room(
                    items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': blocks},
                    health=health, nearest_hostile=hostile,
                )
                state.set_sealed_shelter({**state.get_sealed_shelter(), 'entered_at': float('inf')})
                self.assertEqual(RulePlanner().choose(state).skill.name, 'night_shelter')

    def test_sealed_mine_can_branch_with_two_spare_plugs(self):
        world = MineWorld(y=16, cobble=8)
        world.items.update(stone_sword=1)
        ex, state = world.underground_session()
        planner = RulePlanner(ledger=())
        drive(planner.choose(state).skill, ex, state)
        info = state.get_sealed_shelter()
        plugs = info['exit_plan']['seal_cells']
        world.items.update(cobblestone=2, raw_iron=8)
        world.items.pop('bread')
        world.pick_uses['stone_pickaxe'] = info['exit_pick_uses'] + 1
        ore = (0, 16, -1)
        world.blocks[ore] = 'iron_ore'
        world.st['food'] = 16  # Below the travel reserve, within the existing deep-work gate.
        state.set_status(world.status())
        state.set_inventory(world.inventory())
        skill = planner.choose(state).skill
        self.assertEqual(skill.name, 'night_mine_branch')
        drive(skill, ex, state)
        self.assertGreater(state.count('raw_iron'), 8)
        self.assertEqual(world.pick_uses['stone_pickaxe'], info['exit_pick_uses'])
        self.assertTrue(all(world.blocks.get(cell) == 'cobblestone' for cell in plugs))

    def test_hungry_injured_miner_without_working_pick_uses_iron_at_existing_table(self):
        world = MineWorld(y=42, cobble=8)
        ex, state = world.underground_session()
        planner = RulePlanner()
        drive(planner.choose(state).skill, ex, state)
        info = state.get_sealed_shelter()
        world.items.pop('stone_pickaxe')
        world.items.pop('bread')
        world.st.update(health=5.0, food=4)
        state.set_status(world.status())
        world.items.update(iron_ingot=3, stick=2)
        state.set_inventory(world.inventory())
        table = (0, world.y + 1, -1)
        world.blocks[table] = 'crafting_table'
        state.set_sealed_shelter({**info, 'work_stations': {'crafting_table': table}})

        def craft(world, *, item, count, **_):
            self.assertEqual((item, count), ('iron_pickaxe', 1))
            world.items['iron_ingot'] -= 3
            world.items['stick'] -= 2
            world.items[item] = 1
            return {'crafted': item, 'gained': 1, 'used_table': True}

        world.queue('craft', craft)
        work = planner.choose(state).skill
        self.assertEqual(work.name, 'craft_iron_gear')
        self.assertEqual(work.args['item'], 'iron_pickaxe')
        origin = state.pos
        drive(work, ex, state)
        self.assertEqual(state.count('iron_pickaxe'), 1)
        self.assertEqual(state.pos, origin)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_local_descent_refusal_cools_shelter_for_45_seconds(self):
        cases = (
            ('敌情、血量或补粮变化，暂停支线开挖', lambda msg: Replan(msg)),
            ('dig_unconfirmed: 下探格开挖结果未确认', lambda msg: Replan(msg)),
            ('下探格开挖结果未确认', lambda msg: MineStepUnsafe('cut', msg)),
        )
        for message, make_error in cases:
            with self.subTest(message=message):
                world, ex, state = self.room(
                    items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2},
                )
                info = {**state.get_sealed_shelter(), 'entered_at': float('inf')}
                state.set_sealed_shelter(info)
                night_mine_entry._DESCENT_PAUSE_COOLDOWN.pop(state, None)
                skill = RulePlanner().choose(state).skill
                self.assertEqual(skill.name, 'night_shelter_descent')
                with patch.object(night_mine_entry, 'mine_enclosed_branch',
                                  side_effect=make_error(message)):
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(skill, ex, state)
                err = caught.exception
                self.assertEqual(err.missing_predicate, 'safe_descent_work')
                self.assertEqual(err.searched_volume, '封口避难所下阶作业条件')
                self.assertEqual(err.wake_on, 'cooldown')
                self.assertEqual(err.retry_after_s, 45.0)
                self.assertEqual(str(err), message)
                self.assertEqual(state.get_sealed_shelter(), info)
                self.assertEqual(NightShelterDescent.blocked(state), '没有可安全下探的原地封口洞')
                self.assertFalse(NightShelterDescent._ready(state, state.st, state.get_sealed_shelter()))
                self.assertNotEqual(RulePlanner().choose(state).skill.name, 'night_shelter_descent')

    def test_descent_pause_cooldown_expires_after_45_seconds(self):
        world, ex, state = self.room(items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2})
        state.set_sealed_shelter({**state.get_sealed_shelter(), 'entered_at': float('inf')})
        night_mine_entry._DESCENT_PAUSE_COOLDOWN.pop(state, None)
        now = 1000.0
        with patch.object(night_mine_entry, 'monotonic', return_value=now), patch.object(
                night_mine_entry, 'mine_enclosed_branch',
                side_effect=Replan('敌情、血量或补粮变化，暂停支线开挖')):
            with self.assertRaises(EnvBlocked):
                drive(RulePlanner().choose(state).skill, ex, state)
        with patch.object(night_mine_entry, 'monotonic', return_value=now + 44.9):
            self.assertFalse(NightShelterDescent._ready(state, state.st, state.get_sealed_shelter()))
            self.assertNotEqual(NightShelterDescent.blocked(state), '')
        with patch.object(night_mine_entry, 'monotonic', return_value=now + 45.1):
            self.assertTrue(NightShelterDescent._ready(state, state.st, state.get_sealed_shelter()))
            self.assertEqual(NightShelterDescent.blocked(state), '')

    def test_urgent_pause_is_not_converted_to_descent_cooldown(self):
        world, ex, state = self.room(items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2})
        state.set_sealed_shelter({**state.get_sealed_shelter(), 'entered_at': float('inf')})
        night_mine_entry._DESCENT_PAUSE_COOLDOWN.pop(state, None)

        def refuse(*_args, **_kwargs):
            state.safety_intent = {'severity': 'urgent', 'kind': 'flee'}
            raise Replan('敌情、血量或补粮变化，暂停支线开挖')

        with patch.object(night_mine_entry, 'mine_enclosed_branch', side_effect=refuse):
            with self.assertRaises(Replan) as caught:
                drive(RulePlanner().choose(state).skill, ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertNotIn(state, night_mine_entry._DESCENT_PAUSE_COOLDOWN)

    def test_in_flight_cut_is_repaired_instead_of_cooled_down(self):
        world, ex, state = self.room(items={'stone_pickaxe': 1, 'stone_sword': 1, 'cobblestone': 2})
        state.set_sealed_shelter({**state.get_sealed_shelter(), 'entered_at': float('inf')})
        night_mine_entry._DESCENT_PAUSE_COOLDOWN.pop(state, None)

        def refuse(_ex, _state, info, **_kwargs):
            info['pending_cut'] = (-1, 63, 0)
            state.set_sealed_shelter(info)
            raise Replan('下探格开挖结果未确认')

        with patch.object(night_mine_entry, 'mine_enclosed_branch', side_effect=refuse):
            with self.assertRaises(Replan) as caught:
                drive(RulePlanner().choose(state).skill, ex, state)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertNotIn(state, night_mine_entry._DESCENT_PAUSE_COOLDOWN)
        self.assertEqual(state.get_sealed_shelter()['pending_cut'], (-1, 63, 0))
