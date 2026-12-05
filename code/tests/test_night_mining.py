import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import REGISTRY, make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.camp_access import observe_camp_deposit_access
from mcagent.skills.mine_shelter import can_seal_mine
from mcagent.skills.ore_ledger import OrePickupFull
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for

from tests.test_client_get_section import bind_sections
from tests.test_night_mine_entry import _SurfaceWorld
from tests.test_sprint1_camp_base import CampGridWorld
from tests.test_terrain_view import _Gateway
from tests.test_underground_night import MineWorld


class NightMiningTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def session(self, *goals, tick=11000, y=-30, **status):
        world = MineWorld(y=y, cobble=32, pick='iron_pickaxe')
        world.items.update(shield=1, diamond=4, bucket=1)
        world.st.update(is_day=tick < 12600, time_of_day=tick, **status)
        ex, state = world.underground_session()
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        return world, ex, state, RulePlanner(ledger=tuple(GOAL_MAP[g] for g in goals))

    def seal(self, rules, ex, state):
        choice = rules.choose(state)
        self.assertEqual(choice.skill and choice.skill.name, 'night_shelter', choice.reason)
        drive(choice.skill, ex, state)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_night_lava_goal_preempts_stockpiling_after_gear_and_diamonds(self):
        # C-646 only supplied diamond/iron in a real mine; C-080's sheltered handoff
        # used a different selector, so neither could schedule lava here.
        world, ex, state, rules = self.session('lava_bucket', tick=16000)
        self.seal(rules, ex, state)
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        choice = rules.choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args['item']), ('night_mine_materials', 'lava_bucket'))
        self.assertEqual(choice.goal_work_for, 'lava_bucket')

    def test_night_flint_cuts_one_foot_level_pocket_and_reuses_it(self):
        world, ex, state, rules = self.session('enter_the_nether', tick=16000, y=5)
        world.items['gravel'] = 4
        self.seal(rules, ex, state)
        before = world.blocks.copy()
        info = state.get_sealed_shelter()
        reserve = info['exit_pick_uses']
        world.pick_uses['iron_pickaxe'] = reserve + 1
        state.invalidate_inventory()
        state.refresh_inventory(world)
        world.calls.clear()
        dig = world.dig
        get_block = world.get_block
        drops = iter(('gravel', 'flint'))

        def dig_with_drop(pos, *, tool, collect, stop_on):
            self.assertFalse(collect)
            block = world.blocks[tuple(pos)]
            self.assertEqual(tool, 'hand' if block == 'gravel' else 'iron_pickaxe')
            if block == 'gravel':
                self.assertNotEqual(world.held, 'iron_pickaxe')  # "hand" retains the equipped item.
            result = dig(pos, tool=tool, collect=collect, stop_on=stop_on)
            if block == 'gravel':
                item = next(drops)
                world.items[item] = world.items.get(item, 0) + 1
            return result

        def block_snapshot(pos):
            return {**get_block(pos), 'diggable': True, 'harvest_tool_ok': True}

        skill = make('night_mine_materials', {'item': 'flint'})
        self.assertTrue(skill.can_start(state))
        with patch.object(world, 'dig', side_effect=dig_with_drop), patch.object(
            world, 'get_block', side_effect=block_snapshot,
        ):
            drive(skill, ex, state)
        actions = [(op, tuple(req['pos'])) for op, req in world.calls if op in ('dig', 'place', 'move_to')]
        cell = actions[0][1]
        self.assertIn(cell, ((0, world.y, -1), (0, world.y, 1)))
        self.assertEqual(actions, [(op, cell) for op in ('dig', 'place', 'dig', 'place', 'dig')])
        del before[cell]
        self.assertEqual(world.blocks, before)
        self.assertEqual(state.pos, [.5, world.y, .5])
        self.assertEqual(state.count('flint'), 1)
        self.assertEqual(world.pick_uses['iron_pickaxe'], reserve)
        self.assertIn(cell, state.get_sealed_shelter()['work_air'])
        self.assertEqual(state.get_sealed_shelter()['exit_plan'], info['exit_plan'])

    def test_night_flint_no_safe_pocket_suppresses_redispatch(self):
        for condition in ('ore_and_open_back', 'exit_pick_reserve'):
            with self.subTest(condition=condition):
                world, ex, state, rules = self.session('enter_the_nether', tick=16000, y=5)
                world.items['gravel'] = 4
                self.seal(rules, ex, state)
                info = state.get_sealed_shelter()
                if condition == 'ore_and_open_back':
                    for y in (world.y, world.y + 1):
                        world.blocks[0, y, -1] = 'iron_ore'
                        del world.blocks[0, y, 2]  # The opposite wall would open onto unverified air.
                else:
                    world.pick_uses['iron_pickaxe'] = info['exit_pick_uses']
                    state.invalidate_inventory()
                    state.refresh_inventory(world)

                world.calls.clear()
                skill = make('night_mine_materials', {'item': 'flint'})
                with patch('mcagent.skills.night_mine_materials.monotonic', return_value=1000):
                    [deferred] = drive(skill, ex, state)
                self.assertGreater(deferred['retry_after_s'], 30)
                with patch('mcagent.skills.night_mine_materials.monotonic', return_value=1031):
                    self.assertFalse(make('night_mine_materials', {'item': 'flint'}).can_start(state))
                self.assertEqual(world.calls, [])
                self.assertEqual(state.count('gravel'), 4)

    def test_night_flint_exhausted_stock_defers_next_dispatch(self):
        world, ex, state, rules = self.session('enter_the_nether', tick=16000, y=5)
        world.items['gravel'] = 1
        self.seal(rules, ex, state)
        cell = (0, world.y + 1, 1)
        del world.blocks[cell]
        skill = make('night_mine_materials', {'item': 'flint'})
        world.calls.clear()
        # Unlike collected drops, the default collect=False dig does not add loot to this fixture.
        with patch('mcagent.skills.night_mine_materials.sleep'):
            records = drive(skill, ex, state)
        [deferred] = [row for row in records if row['op'] == 'night_mine_material_deferred']
        self.assertGreater(deferred['retry_after_s'], 30)
        self.assertEqual([(op, tuple(req['pos'])) for op, req in world.calls if op in ('dig', 'place')],
                         [('place', cell), ('dig', cell)])
        self.assertEqual(state.count('gravel'), 0)
        self.assertEqual(state.count('flint'), 0)
        world.items['gravel'] = 1
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self.assertFalse(make('night_mine_materials', {'item': 'flint'}).can_start(state))

    def test_completed_scoring_goals_do_not_stop_enclosed_branch_work(self):
        world, ex, state, rules = self.session('lava_bucket')
        rules.completed_advancements.add('minecraft:story/lava_bucket')
        self.seal(rules, ex, state)
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        work = rules.choose(state).skill
        self.assertEqual((work.name, work.args['item']), ('night_mine_branch', 'prospect'))
        drive(work, ex, state)
        info = state.get_sealed_shelter()
        self.assertGreater(len(info['mine_cells']), 1)
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in info['exit_plan']['seal_cells']))
        self.assertTrue(all(p[1] == world.y for p in info['mine_cells']))

    def test_full_sealed_mine_declutters_then_resumes_blocked_ore_work(self):
        for name, item in (('smelt_iron', 'raw_iron'), ('mine_diamond', 'diamond'),
                           ('night_mine_branch', 'raw_iron')):
            with self.subTest(work=name):
                world, ex, state, rules = self.session(tick=16000, y=2)
                if name == 'mine_diamond':
                    del world.items['diamond']
                self.seal(rules, ex, state)
                world.st['nearest_hostile'] = {'id': 42, 'name': 'zombie', 'dist': 8}
                world.hostiles = [{**world.st['nearest_hostile'], 'pos': [0.5, 10, 0.5]}]
                rules.station_client = world
                bind_sections(world, state)
                state.set_status(world.status())
                bag = world.inventory()
                bag['items'].extend({'name': 'bread', 'count': 64, 'slot': i}
                                    for i in range(len(bag['items']), 35))
                junk = {'name': 'rotten_flesh', 'count': 8, 'slot': 35}
                bag['items'].append(junk)
                bag['empty_slots'] = 0
                state.set_inventory(bag)

                smelt = make('smelt_iron', {})
                branch = make('night_mine_branch', {'item': 'prospect'})
                diamond = make('mine_diamond', {'count': 4})
                smelt._mine_scope = smelt.cooldown_key(state)
                branch._attempted_scope = branch.cooldown_key(state)
                diamond._mine_scope = diamond.cooldown_key(state)
                info = state.get_sealed_shelter()
                blocked = [(diamond, OrePickupFull(item))] if name == 'mine_diamond' else [
                    (smelt, OrePickupFull(item) if name == 'smelt_iron'
                     else EnvBlocked('找不到干燥出口', missing_predicate='dry_exit',
                                     searched_volume='封口矿段', wake_on='chunk_moved')),
                    (branch, OrePickupFull(item)),
                ]
                for skill, error in blocked:
                    rules.record_environment_block(skill, error, state)
                    if error.missing_predicate == 'dry_exit':
                        fallback = rules._choose_shelter_work(state, state.st, info)
                        self.assertEqual(fallback.skill and fallback.skill.name, 'night_mine_branch', fallback.reason)

                choice = rules._choose_shelter_work(state, state.st, info)
                self.assertEqual(choice.skill and choice.skill.name, 'drop_junk', choice.reason)

                def drop(item, count, *, stop_on=None):
                    self.assertEqual((item, count), ('rotten_flesh', 8))
                    bag['items'].remove(junk)
                    bag['empty_slots'] = 1
                    return {'inventory': bag}

                world.queue('look', {})
                with (patch.object(world, 'inventory', return_value=bag),
                      patch.object(world, 'drop', side_effect=drop, create=True)):
                    drive(choice.skill, ex, state)
                self.assertEqual(state.inventory['empty_slots'], 1)
                self.assertTrue(state.is_in_sealed_shelter())
                choice = rules.choose(state)
                self.assertEqual(choice.skill and choice.skill.name, name, choice.reason)
                for skill, error in blocked:
                    still_blocked = rules.environment_block(skill.cooldown_key(state))
                    self.assertIs(still_blocked, error if error.missing_predicate == 'dry_exit' else None)

    def enclosed_dead_end(self, *, y=12):
        world, ex, state, rules = self.session(
            'crafters_crafting_crafters', 'use_lodestone', 'shiny_gear', tick=16000, y=y,
        )
        for y in (world.y, world.y + 1):
            world.blocks[1, y, 0] = 'stone'  # Only the rear needs sealing on entry.
        self.seal(rules, ex, state)
        info = state.get_sealed_shelter()
        plugs = tuple((x, y, z) for x, z in ((0, -1), (0, 1), (1, 0))
                      for y in (world.y, world.y + 1))
        world.blocks.update(dict.fromkeys(plugs, 'cobblestone'))
        info['breach_plugs'] = plugs
        state.set_sealed_shelter(info)
        return ex, state, rules

    def test_sealed_dead_end_blocks_all_branch_requests_after_first_attempt(self):
        ex, state, rules = self.enclosed_dead_end()
        requests = [make('night_mine_branch', {'item': item})
                    for item in ('redstone', 'raw_iron', 'prospect')]
        for request in requests:
            self.assertTrue(request.can_start(state))
        choice = rules._choose_mine_supply(state, state.get_sealed_shelter())
        self.assertEqual(choice.skill.args['item'], 'redstone')

        before = len(ex.acts)
        with self.assertRaises(EnvBlocked) as missing:
            drive(choice.skill, ex, state)
        self.assertEqual(len(ex.acts), before)
        self.assertEqual(missing.exception.missing_predicate, 'nearby_branch_ore')
        self.assertTrue(state.get_sealed_shelter()['mining_exhausted'])
        rules.record_environment_block(choice.skill, missing.exception, state)

        for request in requests:
            with self.subTest(item=request.args['item']):
                self.assertIs(rules.environment_block(request.cooldown_key(state)), missing.exception)
                self.assertFalse(request.can_start(state))
        self.assertIsNone(rules._choose_mine_supply(state, state.get_sealed_shelter()))

    def test_prior_diamond_stop_prevents_first_branch_dispatch(self):
        for y, exhausted in ((12, False), (-54, True)):
            with self.subTest(y=y):
                ex, state, rules = self.enclosed_dead_end(y=y)
                if not exhausted:
                    # The shallow route is abandoned only after all directions show a fluid veto.
                    ex.client.blocks.update({(x, y - 2, z): 'lava'
                                             for x, z in ((-1, 0), (0, -1), (1, 0), (0, 1))})
                diamond = make('mine_diamond', {'count': 5})
                self.assertTrue(diamond.can_start(state))
                with self.assertRaises(EnvBlocked):
                    drive(diamond, ex, state)
                self.assertEqual(bool(state.get_sealed_shelter().get('mining_exhausted')), exhausted)
                self.assertIsNone(rules._choose_mine_supply(state, state.get_sealed_shelter()))

    def test_elapsed_branch_budget_prevents_further_cuts(self):
        world, ex, state, rules = self.session()
        self.seal(rules, ex, state)
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        work = rules.choose(state).skill
        with (patch('mcagent.skills.night_mine_branch.monotonic', return_value=100),
              patch('mcagent.skills.mine_shelter.monotonic', return_value=280),
              self.assertRaisesRegex(Replan, '预算')):
            drive(work, ex, state)
        self.assertFalse(world.dug_with)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_dusk_reentry_is_selected_before_exposed_shelter_or_surface_goals(self):
        # C-080's pick-craft path did not apply when already holding a pick; the
        # subsequent exposed-night veto (C-843/C-826) had no old-shaft entry step.
        # C-646 only had a seal path after the bot was already on the mine trail.
        for distance in (None, 30):
            with self.subTest(distance=distance):
                world = _SurfaceWorld(tick=12300)
                route = world.staircase(distance) if distance is not None else None
                ex, state = world.session()
                if route is not None:
                    memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
                rules = RulePlanner(ledger=(GOAL_MAP['breed_an_animal'],))
                choice = rules.choose(state)
                self.assertEqual(choice.skill and choice.skill.name, 'night_mine_entry', choice.reason)
                drive(choice.skill, ex, state)
                self.assertTrue(state.is_in_sealed_shelter())
                if route is None:
                    self.assertLessEqual(state.pos[1], 56)
                else:
                    self.assertIn(tuple(state.get_sealed_shelter()['pos']), route[1:])

    def test_dusk_entry_rejects_bad_surface_until_reaching_dry_ground(self):
        world = _SurfaceWorld(tick=12300)
        world.blocks.update({
            (0, 63, 0): 'ice', (0, 62, 0): 'water',
            (1, 63, 0): 'water',
            (2, 63, 0): 'oak_leaves',
            (3, 64, 0): 'water',
            (4, 65, 0): 'stone',
            (5, 66, 0): 'stone',
            (6, 64, 0): 'short_grass', (6, 66, 0): 'oak_leaves',
        })
        _, state = world.session()
        self.observe_from_sections(world, state)
        rules = RulePlanner(ledger=())
        for x in range(6):
            with self.subTest(x=x):
                state.set_status({**state.st, 'pos': [x + 0.5, 64, 0.5]})
                self.assertIsNone(rules._choose_dusk_mine_entry(state))

        state.set_status({**state.st, 'pos': [6.5, 64, 0.5]})
        decision = rules._choose_dusk_mine_entry(state)
        self.assertIsNotNone(decision)
        self.assertEqual(decision.skill.name, 'night_mine_entry')

    def test_early_dusk_preserves_nearby_trade(self):
        world = _SurfaceWorld(tick=11000)
        world.items.update(iron_pickaxe=1, emerald=5, bread=12)
        _, state = world.session()
        memo_for(state).record_landmark('village', (10, 64, 0))
        rules = RulePlanner(ledger=(GOAL_MAP['trade'],))
        choice = rules.choose(state)
        self.assertEqual(choice.skill and choice.skill.name, 'trade_villager', choice.reason)

    def test_late_dusk_preserves_ready_camp_deposit(self):
        chest = (2, 64, 0)
        world = CampGridWorld(pos=(0.5, 64, 0.5),
                              items={'stone_pickaxe': 1, 'cobblestone': 32, 'lapis_lazuli': 8},
                              blocks={chest: 'chest', (0, 63, 0): 'stone'})
        world.st.update(is_day=True, time_of_day=12300)
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        observe_camp_deposit_access(ex, state)
        choice = RulePlanner(ledger=()).choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args['mode']), ('manage_camp_chest', 'deposit'))
        drive(choice.skill, ex, state)
        self.assertEqual(world.containers[chest], {'lapis_lazuli': 8})

    def test_nearby_night_camp_yields_to_safe_mine_entry_during_first_iron_rush(self):
        world = _SurfaceWorld(tick=12300)
        route = world.staircase(30)
        _, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        memo.set_camp((6, 64, 0), shelter_tier=1)
        names = ('enter_spawn_shelter', 'night_shelter', 'night_mine_entry')
        rules = RulePlanner(ledger=(), registry={name: REGISTRY[name] for name in names})
        self.assertIsNone(rules.choose_proactive_survival(state))
        state.set_status({**state.st, 'time_of_day': 12600, 'is_day': False})
        choice = rules.choose(state)
        self.assertEqual(choice.skill and choice.skill.name, 'enter_spawn_shelter', choice.reason)

        opening = RulePlanner(registry=rules.registry, gate_first_iron=True)
        choice = opening.choose(state)
        self.assertEqual(choice.skill and choice.skill.name, 'night_mine_entry', choice.reason)

    def observe_from_sections(self, world, state):
        gateway = _Gateway()
        gateway.position = state.pos
        gateway.blocks = world.blocks
        client = Client(Config('http://example.invalid', '', '', max_rps=100000))
        self.addCleanup(client.session.close)
        client._call = gateway
        client.status()
        state.terrain_view = client.terrain_view

    def test_daytime_stone_mine_skips_each_ore_request_and_returns_to_surface(self):
        world, _, state, rules = self.session(
            'enchant_item', 'crafters_crafting_crafters', 'use_lodestone', tick=6000, y=42,
        )
        self.observe_from_sections(world, state)
        for item in ('lapis_lazuli', 'redstone', 'raw_iron'):
            with self.subTest(item=item):
                self.assertFalse(make('night_mine_branch', {'item': item}).can_start(state))
        choice = rules._choose_explore_fallback(state, scout_radius=16, scout_reason='地表探图')
        self.assertEqual(choice.skill and choice.skill.name, 'return_to_surface', choice.reason)

    def test_daytime_stale_ore_lead_pauses_other_items_until_inventory_changes(self):
        world, ex, state, rules = self.session(tick=6000, y=42)
        ore = (0, world.y + 1, -1)
        world.blocks[ore] = 'lapis_ore'
        cache = voxel_cache_for(state)
        cache.ingest_find_blocks(world.find_blocks(types=['lapis_ore'], radius=5))
        skill = rules._try_make('night_mine_branch', {'item': 'lapis_lazuli'}, state)
        self.assertIsNotNone(skill)
        world.blocks[ore] = 'stone'  # Removed externally after dispatch: the observation is stale.
        with self.assertRaises(EnvBlocked) as missing:
            drive(skill, ex, state)
        self.assertEqual(missing.exception.missing_predicate, 'nearby_branch_ore')
        self.assertEqual(missing.exception.wake_on, 'cell_or_inventory_changed')
        self.assertFalse(world.dug_with)
        rules.record_environment_block(skill, missing.exception, state)

        world.blocks[ore] = 'iron_ore'
        cache.ingest_find_blocks(world.find_blocks(types=['iron_ore'], radius=5))
        self.assertIsNone(rules._try_make('night_mine_branch', {'item': 'raw_iron'}, state))
        world.items['bread'] += 1
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        rules.refresh_environment_blocks(state)
        iron = rules._try_make('night_mine_branch', {'item': 'raw_iron'}, state)
        self.assertIsNotNone(iron)
        drive(iron, ex, state)
        self.assertEqual(state.count('raw_iron'), 1)

    def test_daytime_underground_fallback_tries_local_work_before_ascent(self):
        world, ex, state, rules = self.session(tick=6000)
        world.blocks[0, world.y + 1, -1] = 'iron_ore'
        self.observe_from_sections(world, state)
        choice = rules._choose_explore_fallback(state, scout_radius=16, scout_reason='地表探图')
        self.assertEqual(choice.skill and choice.skill.name, 'night_mine_branch', choice.reason)
        drive(choice.skill, ex, state)
        self.assertEqual(state.count('raw_iron'), 1)
        self.assertEqual(state.pos, [0.5, world.y, 0.5])

    def test_dusk_surface_task_and_exploration_handoff_seal_existing_mine(self):
        for mode in ('goal', 'fallback'):
            with self.subTest(mode=mode):
                _, ex, state, rules = self.session('breed_an_animal')
                if mode == 'goal':
                    choice = rules._gate_surface_dispatch(state, PlanDecision(make('breed_animal'), 'rule', '地表繁殖'))
                else:
                    choice = rules._choose_explore_fallback(state, scout_radius=16, scout_reason='地表探图')
                self.assertEqual(choice.skill and choice.skill.name, 'night_shelter', choice.reason)
                drive(choice.skill, ex, state)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertIsNotNone(rules.choose(state).skill)

    def test_dusk_unsealable_stance_does_not_wait_for_dawn(self):
        world, _, state, rules = self.session('breed_an_animal', tick=10787)
        del world.items['cobblestone']
        state.set_inventory(world.inventory())
        choice = rules._gate_surface_dispatch(state, PlanDecision(make('breed_animal'), 'rule', '地表繁殖'))
        self.assertEqual(choice.skill and choice.skill.name, 'return_to_surface', choice.reason)
        self.assertNotEqual(choice.idle_wake_on, 'day')

    def test_dusk_food_floor_matches_depth_of_future_seal(self):
        # G-2370/seg-000: tick 10787, Y=27, 13.808 HP and 4 hunger without food.
        for y, food, expected in ((27, 4, 'return_to_surface'), (39, 13, 'return_to_surface'),
                                  (39, 14, 'night_shelter'), (40, 17, 'return_to_surface'),
                                  (40, 18, 'night_shelter')):
            with self.subTest(y=y, food=food):
                world, ex, state, rules = self.session('breed_an_animal', tick=10787, y=y,
                                                       health=13.808 if food == 4 else 20, food=food)
                del world.items['bread']
                state.set_inventory(world.inventory())
                self.assertEqual(can_seal_mine(state, state.st), expected == 'night_shelter')
                if expected == 'night_shelter':
                    self.seal(rules, ex, state)
                    state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
                    work = rules.choose(state)
                    self.assertEqual(work.skill and work.skill.name, 'night_mine_branch', work.reason)
                else:
                    for mode in ('urgent', 'goal', 'fallback'):
                        with self.subTest(mode=mode):
                            if mode == 'urgent':
                                choice = rules.choose(state)
                            elif mode == 'goal':
                                choice = rules._gate_surface_dispatch(
                                    state, PlanDecision(make('breed_animal'), 'rule', '地表繁殖'),
                                )
                            else:
                                choice = rules._choose_explore_fallback(state, scout_radius=16, scout_reason='地表探图')
                            self.assertEqual(choice.skill and choice.skill.name, expected, choice.reason)
                            self.assertTrue(choice.brake_safety_return)
                    self.assertFalse(state.is_in_sealed_shelter())

    def test_dusk_emergency_resupply_is_not_delayed_for_mining(self):
        for hp, food in ((20, 0), (9, 13)):
            with self.subTest(hp=hp, food=food):
                world, _, state, rules = self.session('breed_an_animal', health=hp, food=food)
                del world.items['bread']
                state.set_inventory(world.inventory())
                choice = rules.choose(state)
                self.assertEqual(choice.skill and choice.skill.name, 'return_to_surface', choice.reason)
                self.assertTrue(choice.brake_safety_return)
