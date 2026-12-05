import unittest
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.engine import MainLoop
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.combat_eval import should_relog_clear_hostiles
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.diamond_site import DIAMOND_ORES
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron, SmeltSafetyInterrupted, _TripRetreat, has_ready_iron_lease
from mcagent.skills.iron_trip import check_trip_worksite
from mcagent.skills.mine_return import recorded_mine_waypoints, return_to_surface_from_mine
from mcagent.skills.mine_shelter import can_seal_mine, mine_enclosed_branch, mine_night_site, mine_shelter_retreat
from mcagent.skills.night_mine_branch import NightMineBranch
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_client_get_section import bind_sections


class MineWorld(ScriptedWorld):
    PICK_MAX = {'wooden_pickaxe': 59, 'stone_pickaxe': 131, 'copper_pickaxe': 190, 'iron_pickaxe': 250}

    def __init__(self, *, y=12, cobble=8, pick='stone_pickaxe'):
        self.y = y
        blocks = {(x, dy, z): 'deepslate' if y < 0 else 'stone'
                  for x in range(-9, 10) for dy in range(y - 2, y + 5) for z in range(-9, 10)}
        for x in range(-2, 3):
            for dy in (y, y + 1):
                del blocks[x, dy, 0]
        super().__init__(pos=(0.5, y, 0.5), blocks=blocks,
                         items={'cobblestone': cobble, pick: 1, 'bread': 2})
        self.st.update(dimension='overworld', is_day=False, time_of_day=12630, on_ground=True)
        self.held = pick
        self.pick_uses = {pick: self.PICK_MAX[pick]}
        self.dug_with = []
        self.hostiles = []

    def get_entities(self, radius=32, types=None):
        return {'entities': [mob for mob in self.hostiles if mob['dist'] <= radius]}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv['items']:
            name = row['name']
            if name in self.pick_uses:
                row['durability_used'] = self.PICK_MAX[name] - self.pick_uses[name]
        inv['held'] = next((row.copy() for row in inv['items'] if row['name'] == self.held), None)
        return inv

    def equip(self, item, slot='hand', *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == 'hand':
            self.held = item
        return result

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        name = self.blocks.get(tuple(pos))
        drop = {'iron_ore': 'raw_iron', 'diamond_ore': 'diamond', 'deepslate_diamond_ore': 'diamond'}.get(name)
        # With no explicit /dig tool, the gateway takes the best suitable pick, not the hand.
        used = tool or max(self.pick_uses, key=self.PICK_MAX.__getitem__)
        if used != 'hand' and self.pick_uses.get(used, 0) <= 0:
            raise AssertionError(f'dig at {pos} requested unavailable pick {used}')
        if drop == 'diamond' and used != 'iron_pickaxe':
            raise AssertionError(f'diamond dig at {pos} used {used}')
        result = super().dig(pos, collect=collect and drop is None and used != 'hand', stop_on=stop_on)
        if name not in (None, 'air', 'cave_air', 'void_air'):
            self.dug_with.append((tuple(pos), name, collect, used))
            if used != 'hand':
                self.held = used
                self.pick_uses[used] -= 1
                if self.pick_uses[used] == 0:
                    del self.pick_uses[used], self.items[used]
                    self.held = None
            result['tool'] = used
        if drop and collect and result.get('dug'):
            self.items[drop] = self.items.get(drop, 0) + 1
        return result

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        rows = []
        for (x, y, z), name in self.blocks.items():
            if name in types and any(p not in self.blocks for p in (
                    (x, y - 1, z), (x, y + 1, z), (x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1))):
                rows.append({'name': name, 'pos': [x, y, z]})
        return {'blocks': rows[:limit]}

    def underground_session(self):
        ex, state = self.session()
        y = self.y
        memo_for(state).set_mine_shaft((-3, y + 1, 0), lowest_pos=(2, y, 0), route=(
            (-3, y + 1, 0), (-2, y, 0), (-1, y, 0), (0, y, 0), (1, y, 0), (2, y, 0),
        ))
        return ex, state

    def off_center_stair_session(self):
        y = self.y
        self.blocks = {(z, dy, -x): name for (x, dy, z), name in self.blocks.items()}
        del self.blocks[0, y + 2, 0], self.blocks[0, y + 2, 1]
        self.blocks[0, y, 1] = 'stone'
        self.st['pos'] = [0.5, y, 0.7]
        ex, state = self.session()
        memo_for(state).set_mine_shaft((0, y + 2, 2), lowest_pos=(0, y, -1), route=(
            (0, y + 2, 2), (0, y + 1, 1), (0, y, 0), (0, y, -1),
        ))
        return ex, state


def actions(world):
    return [(kind, tuple(req.get('pos') or ())) for kind, req in world.calls
            if kind in ('move_to', 'dig', 'place')]


class UndergroundNightTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def seal(self, world):
        ex, state = world.underground_session()
        planner = RulePlanner()
        self.dispatch_seal(planner, ex, state)
        return ex, state, planner

    def dispatch_seal(self, planner, ex, state):
        shelter = planner.choose(state).skill
        self.assertEqual(shelter.name, 'night_shelter')
        drive(shelter, ex, state)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_sealed_mine_dispatches_and_mines_with_an_isolated_hostile(self):
        for pick, skill_name, ore, drop in (
            ('stone_pickaxe', 'smelt_iron', 'iron_ore', 'raw_iron'),
            ('iron_pickaxe', 'mine_diamond', 'diamond_ore', 'diamond'),
        ):
            for opening in ('sealed', 'around_wall', 'head_ray', 'unloaded', 'opened_after_dispatch'):
                with self.subTest(pick=pick, opening=opening):
                    world = MineWorld(y=52, pick=pick)
                    ex, state, _ = self.seal(world)
                    y = world.y
                    target = (0, y, -1)
                    world.blocks[target] = ore
                    world.items.update(furnace=1, coal=2)
                    state.refresh_inventory(world)
                    dy = 4 if opening == 'unloaded' else 0
                    mob = {'id': 42, 'name': 'zombie', 'pos': [4.5, y + dy, 0.5], 'dist': (16 + dy ** 2) ** .5}
                    world.hostiles = [mob]
                    world.st['nearest_hostile'] = {k: v for k, v in mob.items() if k != 'pos'}
                    for h in (y, y + 1):
                        world.blocks.pop((4, h, 0))
                    bypass = [(x, h, 1) for h in (y, y + 1) for x in range(5)]
                    if opening == 'around_wall':
                        for cell in bypass:
                            world.blocks.pop(cell)
                    elif opening == 'head_ray':
                        for x in range(1, 4):
                            world.blocks.pop((x, y + 1, 0), None)
                    reads = bind_sections(world, state, unloaded=opening == 'unloaded')
                    state.refresh_status(world, max_age_s=0)
                    world.calls.clear()
                    choice = RulePlanner(station_client=world).choose(state).skill
                    dispatched = opening in ('sealed', 'opened_after_dispatch')
                    self.assertEqual(choice.name, skill_name if dispatched else 'night_shelter')
                    self.assertTrue(reads)
                    self.assertEqual(len(reads), len(set(reads)))
                    if opening == 'sealed':
                        # Drive the selected skill until it has completed the first ore cut.
                        def until_ore():
                            while not choice.step(ex, state):
                                yield choice.last
                                if target not in world.blocks:
                                    return

                        try:
                            drive(until_ore(), ex)
                        finally:
                            choice.abort()
                        self.assertIn(('dig', target), actions(world))
                        state.refresh_inventory(world)
                        self.assertEqual(state.count(drop), 1)
                    elif opening == 'opened_after_dispatch':
                        for cell in bypass:
                            world.blocks.pop(cell)
                            state.terrain_view.invalidate(cell, radius=1)
                        with self.assertRaisesRegex(Replan, '当前不宜继续开挖封口矿段'):
                            drive(choice, ex, state)
                        self.assertEqual(actions(world), [])
                    else:
                        self.assertEqual(actions(world), [])

    def shallow_shelter(self, *, level_steps=1):
        world = MineWorld(y=72, pick='iron_pickaxe')
        y = world.y
        seals = ((-1, y, 0), (-1, y + 1, 0))
        world.blocks.update(dict.fromkeys(seals, 'cobblestone'))
        for x in (1, 2):
            world.blocks[x, y, 0] = world.blocks[x, y + 1, 0] = 'stone'
        del world.blocks[1, y + 3, 0]  # Only one layer of roof over the first horizontal tread.
        for x in range(level_steps):
            # The low flank opens to sky, and the forward stair would cut through a thin shelf.
            del world.blocks[x, y + 2, -1], world.blocks[x, y + 2, 1]
            del world.blocks[x + 1, y - 2, 0]
        ex, state = world.session()
        state.set_sealed_shelter({
            'kind': 'alcove', 'dim': 'overworld', 'pos': (0.5, y, 0.5), 'cap': seals[-1],
            'exit_cells': ((-2, y, 0),), 'exit_plan': {'seal_cells': seals},
            'exit_pick_uses': 2, 'mining_exhausted': True,
        })
        skill = MineDiamond(count=1)
        skill.covered_mining = skill.start_from_shelter = True
        return world, ex, state, skill

    def test_shallow_shelter_cuts_level_then_descends_and_records_return(self):
        for level_steps in (1, 2):
            with self.subTest(level_steps=level_steps):
                world, ex, state, skill = self.shallow_shelter(level_steps=level_steps)
                y = world.y
                x = level_steps + 1
                ore = (x, y - 1, 1)
                world.blocks[ore] = 'diamond_ore'
                root = (0.5, y, 0.5)
                level = [(i + 0.5, y, 0.5) for i in range(1, x)]
                stair = (x + 0.5, y - 1, 0.5)

                drive(skill, ex, state)

                cuts = [(i, h, 0) for i in range(1, x) for h in (y + 1, y)]
                cuts.extend((x, h, 0) for h in (y + 1, y, y - 1))
                self.assertEqual([pos for kind, pos in actions(world) if kind == 'dig'], [*cuts, ore])
                self.assertEqual([pos for kind, pos in actions(world) if kind == 'move_to'], [*level, stair])
                self.assertEqual(state.count('diamond'), 1)
                self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)), [[root, *level, stair]])
                for i in range(1, x):
                    self.assertEqual(world.blocks[i, y - 1, 0], 'stone')
                    self.assertEqual(world.blocks[i, y + 2, 0], 'stone')

                world.calls.clear()
                world.st.update(is_day=True, time_of_day=0)
                drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
                self.assertEqual(actions(world), [('move_to', pos) for pos in [*reversed(level), root]])
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertTrue(all(world.blocks[cell] == 'cobblestone'
                                    for cell in state.get_sealed_shelter()['exit_plan']['seal_cells']))

    def test_shallow_shelter_refuses_open_or_unstable_level_faces(self):
        for failure, offset, block in (
                ('floor', (1, -1, 0), 'air'), ('roof', (1, 2, 0), 'gravel'),
                ('side', (1, 0, 1), 'air'), ('front', (2, 1, 0), 'water')):
            with self.subTest(failure=failure):
                world, ex, state, skill = self.shallow_shelter()
                x, dy, z = offset
                world.blocks[x, world.y + dy, z] = block

                with self.assertRaises(EnvBlocked):
                    drive(skill, ex, state)

                self.assertEqual(actions(world), [])
                self.assertTrue(state.is_in_sealed_shelter())

    def test_shallow_shelter_rechecks_level_enclosure_after_the_first_cut(self):
        world, ex, state, skill = self.shallow_shelter()
        y = world.y
        original = world.dig

        def dig(pos, **kwargs):
            result = original(pos, **kwargs)
            del world.blocks[2, y + 1, 0]
            return result

        with patch.object(world, 'dig', side_effect=dig), self.assertRaises(Replan):
            drive(skill, ex, state)

        self.assertEqual(actions(world), [('dig', (1, y + 1, 0))])
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)), [])

    def test_shallow_shelter_does_not_cut_a_third_level_tread(self):
        world, ex, state, skill = self.shallow_shelter(level_steps=3)
        y = world.y
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)

        self.assertEqual(actions(world), [
            ('dig', (1, y + 1, 0)), ('dig', (1, y, 0)), ('move_to', (1.5, y, 0.5)),
            ('dig', (2, y + 1, 0)), ('dig', (2, y, 0)), ('move_to', (2.5, y, 0.5)),
        ])
        self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)),
                         [[(0.5, y, 0.5), (1.5, y, 0.5), (2.5, y, 0.5)]])

    def test_mine_site_requires_mapping_status(self):
        _, state = MineWorld().underground_session()
        self.assertIsNotNone(mine_night_site(state, state.st))
        self.assertTrue(can_seal_mine(state, state.st))
        for status in (None, [0.5, 12, 0.5]):
            with self.subTest(status=status):
                self.assertIsNone(mine_night_site(state, status))
                self.assertFalse(can_seal_mine(state, status))

    def test_iron_trip_retreats_on_missing_floor_even_at_night(self):
        world = MineWorld()
        ex, state = world.underground_session()
        skill = SmeltIron()
        skill._begin_trip(ex, state, state.st)
        self.assertTrue(can_seal_mine(state, state.st))
        del world.blocks[0, world.y - 1, 0]
        world.invalidate_block_cache((0, world.y - 1, 0))
        st, blocker = check_trip_worksite(ex, state)
        self.assertIsNone(st)
        with self.assertRaises(_TripRetreat) as raised:
            skill._trip_site(ex, state)
        self.assertEqual(str(raised.exception), blocker)
        self.assertEqual(raised.exception.missing_predicate, 'iron_trip_worksite')
        self.assertEqual(actions(world), [])

    def test_iron_trip_yields_dry_mine_to_night_shelter_at_dusk(self):
        world = MineWorld()
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.underground_session()
        skill = SmeltIron()
        skill._begin_trip(ex, state, state.st)
        self.assertEqual(skill._trip_site(ex, state)['pos'], state.pos)
        world.st.update(is_day=False, time_of_day=12630)
        with self.assertRaises(SmeltSafetyInterrupted):
            skill._trip_site(ex, state)
        self.assertEqual(RulePlanner().choose(state).skill.name, 'night_shelter')
        self.assertEqual(actions(world), [])

    def test_dusk_seals_both_ends_without_moving_and_dawn_reopens(self):
        world = MineWorld()
        ex, state, planner = self.seal(world)
        seals = {(x, y, 0) for x in (-1, 1) for y in (12, 13)}
        self.assertEqual(set(actions(world)), {('place', p) for p in seals})
        self.assertEqual(state.count('cobblestone'), 4)
        world.st.update(is_day=True, time_of_day=0)
        state.refresh_status(world, max_age_s=0)
        drive(planner.choose(state).skill, ex, state)
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertTrue(all(cell not in world.blocks for cell in seals))

    def test_dawn_reopens_when_last_iron_pick_breaks_on_first_plug(self):
        for backup in ('wooden_pickaxe', 'hand'):
            with self.subTest(backup=backup):
                world = MineWorld(y=-39, pick='iron_pickaxe')
                ex, state, planner = self.seal(world)
                plugs = state.get_sealed_shelter()['exit_plan']['seal_cells']
                world.pick_uses['iron_pickaxe'] = 1
                if backup != 'hand':
                    world.items[backup] = 1
                    world.pick_uses[backup] = 37
                world.st.update(is_day=True, time_of_day=0)
                state.set_status(world.status())
                state.set_inventory(world.inventory())

                drive(planner.choose(state).skill, ex, state)

                self.assertEqual(world.dug_with, [
                    (cell, 'cobblestone', False, 'iron_pickaxe' if i == 0 else backup)
                    for i, cell in enumerate(reversed(plugs))
                ])
                self.assertTrue(all(cell not in world.blocks for cell in plugs))
                self.assertIsNone(state.get_sealed_shelter())
                self.assertNotEqual(getattr(planner.choose(state).skill, 'name', None), 'night_shelter')

    def test_off_center_three_high_stair_recenters_before_sealing(self):
        world = MineWorld(y=130)
        ex, state = world.off_center_stair_session()
        self.dispatch_seal(RulePlanner(), ex, state)
        self.assertEqual(actions(world), [
            ('move_to', (0.5, 130.0, 0.5)),
            ('place', (0, 130, -1)), ('place', (0, 131, -1)),
            ('place', (0, 131, 1)), ('place', (0, 132, 1)),
        ])
        self.assertFalse(mine_shelter_retreat(state, state.st))
        self.assertEqual(memo_for(state).mine_shelter_exit(state.world_scope(), (0, 130, 0)),
                         ((0, 131, 1), (0, 132, 1)))

    def test_recenter_rechecks_nearby_hostiles_before_placing_any_plug(self):
        world = MineWorld()
        ex, state = world.off_center_stair_session()
        shelter = RulePlanner().choose(state).skill
        self.assertEqual(shelter.name, 'night_shelter')
        self.assertFalse(shelter.step(ex, state))
        world.st['nearest_hostile'] = {'name': 'zombie', 'dist': 11.0}
        with self.assertRaises(Replan):
            drive(shelter, ex, state)
        self.assertEqual(actions(world), [('move_to', (0.5, 12.0, 0.5))])
        self.assertIsNone(state.get_sealed_shelter())
        self.assertFalse(mine_shelter_retreat(state, state.st))

    def test_prior_exposed_iron_failure_does_not_block_enclosed_iron(self):
        world = MineWorld(y=61)
        world.blocks[0, 62, -2] = 'iron_ore'
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.underground_session()
        planner = RulePlanner()
        failed = SmeltIron()
        error = EnvBlocked('未找到暴露铁矿', missing_predicate='exposed_iron',
                           searched_volume='浅壁', wake_on='cell_or_inventory_changed')
        planner.record_environment_block(failed, error, state)
        failed.mark_failed()
        self.assertIs(planner.environment_block(failed.goal), error)
        self.assertTrue(failed.is_cooling(state))
        world.st.update(is_day=False, time_of_day=12630)
        state.refresh_status(world, max_age_s=0)
        self.dispatch_seal(planner, ex, state)
        work = planner.choose(state).skill
        self.assertIsInstance(work, SmeltIron)
        # Same level and otherwise relog-worthy: C-868's cross-level cover does not mask this guard.
        witch = {'id': 3, 'name': 'witch', 'pos': [13.5, 61, 0.5], 'dist': 13.0, 'type': 'hostile'}
        world.hostiles = [witch]
        world.st['nearest_hostile'] = witch
        state.refresh_status(world, max_age_s=0)
        self.assertFalse(work.step(ex, state))
        self.assertIsNotNone(state.get_sealed_shelter().get('pending_cut'))
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertIsNone(should_relog_clear_hostiles(ex, state, None))
        drive(work, ex, state)
        self.assertGreater(state.count('raw_iron'), 0)
        self.assertNotEqual(work.attempted_scope, failed.goal)
        self.assertIs(planner.environment_block(failed.goal), error)

    def test_dawn_dismantling_defers_relog_then_ignores_witch_below_but_not_inside(self):
        world = MineWorld(y=61)
        ex, state, planner = self.seal(world)
        loop = MainLoop(world, state, ex, CampaignPlanner())
        witch = {'id': 3, 'name': 'witch', 'pos': [13.5, 61, 0.5], 'dist': 13.0, 'type': 'hostile'}
        world.hostiles = [witch]
        world.st.update(is_day=True, time_of_day=0, nearest_hostile=witch)
        state.refresh_status(world, max_age_s=0)
        shelter = planner.choose(state).skill
        self.assertFalse(shelter.step(ex, state))
        self.assertTrue(state.get_sealed_shelter()['opening'])
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertIsNone(should_relog_clear_hostiles(ex, state, None))
        self.assertFalse(loop._maybe_relog_clear_hostiles(shelter))
        for _ in range(5):
            if shelter.step(ex, state):
                break
            self.assertFalse(loop._maybe_relog_clear_hostiles(shelter))
        else:
            self.fail('opening did not finish')
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(state.pos, [0.5, 61.0, 0.5])
        self.assertTrue(all((x, y, 0) not in world.blocks for x in (-1, 1) for y in (61, 62)))
        self.assertEqual(should_relog_clear_hostiles(ex, state, None).reason, 'unwinnable_hostile')

        for pos, dist, expected in (([5.5, 48, 0.5], 13.92, None),
                                    ([5.5, 57.5, 0.5], 6.1, None),
                                    ([0.7, 61, 0.5], 0.2, 'unwinnable_hostile')):
            with self.subTest(pos=pos):
                mob = {**witch, 'pos': pos, 'dist': dist}
                world.hostiles = [mob]
                world.st['nearest_hostile'] = mob
                state.refresh_status(world, max_age_s=0)
                trigger = should_relog_clear_hostiles(ex, state, None)
                self.assertEqual(trigger.reason if trigger else None, expected)
                if expected is None:
                    self.assertFalse(loop._maybe_relog_clear_hostiles())

    def test_sealed_branch_mines_iron_and_diamond(self):
        for y, pick, ore, drop, skill_cls in (
                (12, 'stone_pickaxe', 'iron_ore', 'raw_iron', SmeltIron),
                (-54, 'iron_pickaxe', 'deepslate_diamond_ore', 'diamond', MineDiamond)):
            with self.subTest(ore=ore):
                world = MineWorld(y=y, pick=pick)
                world.blocks[0, y + 1, -2] = ore
                if skill_cls is MineDiamond:
                    world.items['diamond'] = 3  # One ore is still needed to finish the requested batch.
                ex, state, planner = self.seal(world)
                if skill_cls is SmeltIron:
                    world.blocks[2, y, 0] = 'furnace'
                    lease_book_for(state).register_lease(
                        (2, y, 0), input_item='raw_iron', count=1, consumer=SmeltIron.name,
                        ready_at=monotonic() + 600,
                    )
                skill = planner.choose(state).skill
                self.assertIsInstance(skill, skill_cls)
                drive(skill, ex, state)
                self.assertGreater(state.count(drop), 3 if skill_cls is MineDiamond else 0)
                if skill_cls is SmeltIron:
                    self.assertEqual(state.count('iron_ingot'), 0)
                    self.assertEqual(skill.verify_done(state, {}), '')
                self.assertTrue(any(kind == 'move_to' and p[2] != 0.5 for kind, p in actions(world)))
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertTrue(all(world.blocks[x, h, 0] == 'cobblestone'
                                    for x in (-1, 1) for h in (y, y + 1)))
                world.st.update(is_day=True, time_of_day=0)
                state.refresh_status(world, max_age_s=0)
                drive(planner.choose(state).skill, ex, state)
                self.assertFalse(state.is_in_sealed_shelter())
                self.assertEqual(state.pos, [0.5, float(y), 0.5])

    def sealed_fishbone(self):
        world = MineWorld(y=19)
        y = world.y
        root = (0, y, 0)
        plugs = ((-1, y, 0), (-1, y + 1, 0), (2, y, 0), (2, y + 1, 0))
        world.blocks.update(dict.fromkeys(plugs, 'cobblestone'))
        parents = {root: None}
        for direction in (1, -1):
            for step in range(1, 6):
                z = direction * step
                parents[0, y, z] = (0, y, z - direction)
                del world.blocks[0, y, z], world.blocks[0, y + 1, z]
        ex, state = world.underground_session()
        info = {
            'kind': 'mine', 'dim': 'overworld', 'scope': state.world_scope(), 'pos': root, 'cap': plugs[1],
            'mine_cells': parents, 'work_air': tuple((x, h + dy, z) for x, h, z in parents for dy in (0, 1)),
            'exit_cells': ((-2, y, 0),), 'exit_pick_uses': len(plugs), 'exit_plan': {'seal_cells': plugs},
            'breach_plugs': (), 'heading': (1, 0),
        }
        state.set_sealed_shelter(info)
        return world, ex, state, info

    def test_sealed_fishbone_stops_at_unverified_spine_air_without_rewalking(self):
        for level_only in (False, True):
            for verified_offsets in ((), (0,), (1,)):
                with self.subTest(level_only=level_only, verified_offsets=verified_offsets):
                    world, ex, state, info = self.sealed_fishbone()
                    y = world.y
                    # A single foreign air pocket prevents C-1187 from admitting the missing clearance.
                    del world.blocks[1, y + 2, 0]
                    info['work_air'] += tuple((1, y + dy, 0) for dy in verified_offsets)
                    state.set_sealed_shelter(info)
                    self.assertTrue(SmeltIron().can_start(state))
                    self.assertTrue(NightMineBranch().can_start(state))
                    result = []

                    def work():
                        result.append((yield from mine_enclosed_branch(
                            ex, state, info, ores={'iron_ore'}, picks=frozenset({'stone_pickaxe'}),
                            level_only=level_only,
                        )))

                    drive(work(), ex)

                    self.assertEqual(result, [False])
                    self.assertEqual(actions(world), [
                        ('move_to', (0.5, float(y), z + 0.5))
                        for z in (1, 2, 3, 4, 5, 0, -1, -2, -3, -4, -5, 0)
                    ])
                    self.assertTrue(state.is_in_sealed_shelter())
                    self.assertFalse(SmeltIron().can_start(state))
                    self.assertFalse(NightMineBranch().can_start(state))

    def test_sealed_fishbone_stops_before_returning_to_unverified_spine(self):
        world, ex, state, info = self.sealed_fishbone()
        y = world.y
        info['work_air'] = tuple(cell for cell in info['work_air'] if cell != (0, y + 1, 0))
        state.set_sealed_shelter(info)

        drive(mine_enclosed_branch(ex, state, info, ores={'iron_ore'},
                                   picks=frozenset({'stone_pickaxe'}), level_only=True), ex)

        self.assertEqual(actions(world), [
            ('move_to', (0.5, float(y), z + 0.5)) for z in range(1, 6)
        ])
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertFalse(NightMineBranch().can_start(state))

    def test_sealed_fishbone_still_replans_if_night_work_ends_before_return(self):
        world, ex, state, info = self.sealed_fishbone()
        y = world.y

        def work():
            for step in mine_enclosed_branch(ex, state, info, ores={'iron_ore'},
                                             picks=frozenset({'stone_pickaxe'}), level_only=True):
                if step['op'] == 'move_to' and step['pos'][2] == 5.5:
                    world.st.update(is_day=True, time_of_day=0)
                yield step

        with self.assertRaisesRegex(Replan, '矿道移动前封口作业条件已失效'):
            drive(work(), ex)
        self.assertEqual(world.st['pos'], [0.5, float(y), 5.5])
        self.assertFalse(state.get_sealed_shelter().get('mining_exhausted'))

    def test_sealed_mine_descends_to_ore_and_retraces_to_root_at_dawn(self):
        for y, target, pick, ore, drop, skill_cls in (
                (61, 16, 'copper_pickaxe', 'iron_ore', 'raw_iron', SmeltIron),
                (-12, -54, 'iron_pickaxe', 'deepslate_diamond_ore', 'diamond', MineDiamond)):
            with self.subTest(pick=pick):
                world = MineWorld(y=y, pick=pick)
                for h in range(target - 2, y - 2):
                    for x in range(-9, 10):
                        for z in range(-(y - target) - 9, 10):
                            world.blocks[x, h, z] = 'stone' if h > 0 else 'deepslate'
                for z in range(-(y - target) - 7, -2):
                    world.blocks[1, target, z] = ore
                ex, state, planner = self.seal(world)
                info = state.get_sealed_shelter()
                root, seals = info['pos'], info['exit_plan']['seal_cells']

                levels = (-20, target) if skill_cls is MineDiamond else range(y - 1, target - 1, -1)
                for expected_y in levels:
                    work = planner.choose(state).skill
                    self.assertIsInstance(work, skill_cls)
                    drive(work, ex, state)
                    self.assertEqual(state.pos[1], expected_y)
                    self.assertTrue(state.is_in_sealed_shelter())
                if not state.count(drop):
                    drive(planner.choose(state).skill, ex, state)
                self.assertEqual(state.pos[1], target)
                self.assertGreater(state.count(drop), 0)
                self.assertTrue(all(world.blocks[p] == 'cobblestone' for p in seals))

                parents = state.get_sealed_shelter()['mine_cells']
                cell = tuple(int(p // 1) for p in state.pos)
                ascent = []
                for _ in parents:
                    if cell == root:
                        break
                    parent = parents[cell]
                    self.assertEqual(abs(cell[0] - parent[0]) + abs(cell[2] - parent[2]), 1)
                    self.assertIn(parent[1] - cell[1], (0, 1))
                    if parent[1] > cell[1]:
                        x, h, z = cell
                        self.assertTrue(all((x, h + gap, z) not in world.blocks for gap in range(3)))
                    ascent.append(parent)
                    cell = parent
                self.assertEqual(cell, root)
                self.assertEqual(sorted({p[1] for p in ascent if target < p[1] < y}), list(range(target + 1, y)))

                world.calls.clear()
                world.st.update(is_day=True, time_of_day=0)
                state.refresh_status(world, max_age_s=0)
                drive(planner.choose(state).skill, ex, state)
                self.assertEqual(actions(world), [
                    *[('move_to', (x + 0.5, float(h), z + 0.5)) for x, h, z in ascent],
                    *[('dig', p) for p in reversed(seals)],
                ])
                self.assertIsNone(state.get_sealed_shelter())

    def test_sealed_branch_revalidates_air_after_delayed_dig_confirmation(self):
        for case in ('pending_cut', 'unregistered_air', 'open_side'):
            with self.subTest(case=case):
                world = MineWorld(y=19)
                ex, state, _ = self.seal(world)
                info = state.get_sealed_shelter()
                sx, y, sz = info['pos']
                hx, hz = info['heading']
                x, _, z = root = (sx + hx, y, sz + hz)
                tread = (root, (x, y + 1, z))
                for cell in tread:
                    del world.blocks[cell]
                info['work_air'] += tread
                info['mine_cells'][root] = info['pos']
                world.st['pos'] = [x + 0.5, float(y), z + 0.5]
                state.refresh_status(ex.client, max_age_s=0)
                dest = (x - hz, y, z + hx)  # First fishbone rib.
                head = (dest[0], y + 1, dest[2])
                del world.blocks[dest], world.blocks[head]
                # The gateway reported dig_unconfirmed for the foot block before it became air.
                if case == 'pending_cut':
                    info['work_air'] += (head,)
                    info['pending_cut'] = dest
                elif case == 'open_side':
                    del world.blocks[dest[0] + hx, y, dest[2] + hz]
                state.set_sealed_shelter(info)
                world.calls.clear()

                drive(mine_enclosed_branch(ex, state, info, ores=frozenset({'iron_ore'}),
                                           picks=frozenset({'stone_pickaxe'}), level_only=True), ex)

                saved = state.get_sealed_shelter()
                self.assertNotIn('pending_cut', saved)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in info['exit_plan']['seal_cells']))
                moves = [pos for op, pos in actions(world) if op == 'move_to']
                landing = (dest[0] + 0.5, float(y), dest[2] + 0.5)
                if case == 'open_side':
                    self.assertNotIn(landing, moves)
                    self.assertNotIn(dest, saved['work_air'])
                    self.assertNotIn(head, saved['work_air'])
                    self.assertEqual(moves[0], (x + hz + 0.5, float(y), z - hx + 0.5))
                else:
                    self.assertEqual(moves[0], landing)
                    self.assertEqual(saved['mine_cells'][dest], root)
                    self.assertTrue({dest, head}.issubset(saved['work_air']))
                    self.assertFalse({('dig', dest), ('dig', head)}.intersection(actions(world)))

    def sealed_diamond_stair(self):
        world = MineWorld(y=61, pick='iron_pickaxe')
        y = world.y
        world.blocks.update({(x, h, z): 'stone'
                             for x in range(-9, 10) for h in range(y - 11, y - 2) for z in range(-9, 10)})
        ex, state, _ = self.seal(world)
        info = state.get_sealed_shelter()
        info['descent_target_y'] = -54
        state.set_sealed_shelter(info)
        world.calls.clear()
        return world, ex, state, info

    def test_sealed_diamond_batch_stops_at_changed_conditions(self):
        for reason in ('food', 'health', 'dawn', 'seal', 'exit_pick', 'deadline'):
            with self.subTest(reason=reason):
                world, ex, state, info = self.sealed_diamond_stair()
                reserve = info['exit_pick_uses']
                save_shelter = state.set_sealed_shelter
                changed = False
                now = 0

                def after_landing(saved):
                    nonlocal changed, now
                    save_shelter(saved)
                    if changed or len(saved['mine_cells']) != 3:
                        return
                    changed = True
                    if reason == 'food':
                        world.st['food'] = 7
                    elif reason == 'health':
                        world.st['health'] = 9
                    elif reason == 'dawn':
                        world.st.update(time_of_day=23500, is_day=True)
                    elif reason == 'seal':
                        del world.blocks[info['exit_plan']['seal_cells'][0]]
                    elif reason == 'exit_pick':
                        world.pick_uses['iron_pickaxe'] = reserve
                        state.invalidate_inventory()
                    elif reason == 'deadline':
                        now = 1
                    state.refresh_status(world, max_age_s=0)

                state.set_sealed_shelter = after_landing
                with patch('mcagent.skills.mine_shelter.monotonic', side_effect=lambda: now):
                    drive(mine_enclosed_branch(ex, state, info, ores=DIAMOND_ORES,
                                               picks=frozenset({'iron_pickaxe'}), deadline=1), ex)

                self.assertEqual([pos[1] for kind, pos in actions(world) if kind == 'move_to'],
                                 [world.y - 1, world.y - 2])
                self.assertEqual(actions(world)[-1][0], 'move_to')
                saved = state.get_sealed_shelter()
                self.assertEqual(len(saved['mine_cells']), 3)
                self.assertFalse(saved.get('mining_exhausted'))
                self.assertEqual(bool(saved.get('retreat')), reason == 'seal')
                if reason == 'exit_pick':
                    self.assertEqual(world.pick_uses['iron_pickaxe'], reserve)

    def test_sealed_diamond_batch_mines_newly_exposed_ore_before_more_stairs(self):
        world, ex, state, info = self.sealed_diamond_stair()
        dx, dz = info['heading']
        x, y, z = info['pos']
        ore = (x + 2 * dx - dz, y - 2, z + 2 * dz + dx)
        world.blocks[ore] = 'diamond_ore'

        drive(MineDiamond(count=1), ex, state)

        self.assertEqual([pos[1] for kind, pos in actions(world) if kind == 'move_to'],
                         [y - 1, y - 2])
        self.assertEqual(actions(world)[-1], ('dig', ore))
        self.assertEqual(state.count('diamond'), 1)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_productive_sealed_diamond_batches_do_not_mask_real_dispatch_spam(self):
        world = MineWorld(y=34, pick='iron_pickaxe')
        world.items['stone_pickaxe'] = 1
        world.pick_uses['stone_pickaxe'] = world.PICK_MAX['stone_pickaxe']
        world.items['diamond'] = 3
        world.blocks.update({(x, y, z): 'stone'
                             for x in range(-2, 3) for y in range(-56, 32) for z in range(-100, 1)})
        for z in range(-100, -70):
            world.blocks[1, -54, z] = 'deepslate_diamond_ore'
        ex, state, planner = self.seal(world)
        info = state.get_sealed_shelter()
        info['descent_target_y'] = -54
        state.set_sealed_shelter(info)
        with TemporaryDirectory() as run_dir, TemporaryDirectory() as stalled_dir:
            observer = SoakObserver(run_dir)
            stalled = SoakObserver(stalled_dir)
            for target_y in (26, 18, 10, 2, -6, -14, -22, -54):
                work = planner.choose(state).skill
                self.assertIsInstance(work, MineDiamond)
                observer.on_skill_start(work, 'rule', 'sealed diamond stair', state)
                stalled.on_skill_start(work, 'rule', 'sealed diamond stair', state)
                stalled.on_skill_end(work, 'completed', state)
                drive(work, ex, state, max_steps=700)
                observer.on_skill_end(work, 'completed', state)
                self.assertEqual(state.pos[1], target_y)
            observer.on_run_end(state, stop_reason='max_steps')
            stalled.on_run_end(state, stop_reason='max_steps')

            self.assertEqual(observer.skill_stats['mine_diamond']['started'], 8)
            self.assertFalse(list(observer.incidents_dir.glob('*-skill_spam_loop-mine_diamond.json')))
            self.assertTrue(list(stalled.incidents_dir.glob('*-P2-skill_spam_loop-mine_diamond.json')))

    def test_high_sealed_stair_repairs_fluid_breach_before_moving(self):
        world = MineWorld(y=61)
        ex, state, planner = self.seal(world)
        dig = world.dig
        breaches = []

        def dig_into_fluid(pos, collect=True, *, tool=None, stop_on=None):
            result = dig(pos, collect=collect, tool=tool, stop_on=stop_on)
            if pos[1] == 60:
                breaches.append(tuple(pos))
                world.blocks[pos[0], 59, pos[2]] = 'lava'
            return result

        world.dig = dig_into_fluid
        drive(planner.choose(state).skill, ex, state)
        breach, = breaches
        self.assertEqual(actions(world)[-2:], [('dig', breach), ('place', breach)])
        info = state.get_sealed_shelter()
        self.assertNotIn(breach, info['mine_cells'])
        self.assertIn(breach, info['breach_plugs'])
        self.assertEqual(world.blocks[breach], 'cobblestone')
        self.assertTrue(state.is_in_sealed_shelter())

    def test_high_sealed_mine_uses_the_sealed_low_food_floor(self):
        # C-1510: a verified sealed tread keeps working down to food 8 / health 10 with
        # no edible food; only below that floor (or a real emergency ration) does it wait.
        world = MineWorld(y=61, pick='iron_pickaxe')
        world.items.pop('bread')
        _, state, planner = self.seal(world)
        for health, food in ((20, 17), (12, 8)):
            with self.subTest(health=health, food=food):
                world.st.update(health=health, food=food)
                state.refresh_status(world, max_age_s=0)
                self.assertEqual(planner.choose(state).skill.name, 'mine_diamond')
                self.assertTrue(state.is_in_sealed_shelter())
        for health, food in ((13, 20), (9, 20), (20, 7)):
            with self.subTest(health=health, food=food):
                world.st.update(health=health, food=food)
                state.refresh_status(world, max_age_s=0)
                self.assertEqual(planner.choose(state).skill.name, 'night_shelter')
                self.assertTrue(state.is_in_sealed_shelter())
        world.items['bread'] = 2
        state.invalidate_inventory()
        state.refresh_inventory(world)
        world.st.update(health=20, food=8)
        state.refresh_status(world, max_age_s=0)
        self.assertEqual(planner.choose(state).skill.name, 'eat_food')
        self.assertTrue(state.is_in_sealed_shelter())

    def test_enclosed_diamond_branch_spends_stone_on_deepslate_not_iron(self):
        world = MineWorld(y=-54, pick='iron_pickaxe')
        landing = (0, world.y, -1)
        head = (0, world.y + 1, -1)
        ore = (0, world.y + 1, -2)
        world.blocks[ore] = 'deepslate_diamond_ore'
        ex, state, planner = self.seal(world)
        root = (0, world.y, 0)
        before = state.get_sealed_shelter()
        reserve = before['exit_pick_uses']
        world.items['stone_pickaxe'] = 1
        world.items['diamond'] = 3
        # The second corridor cut starts at exactly exit_pick_uses + 1 on this single stone pick.
        world.pick_uses['stone_pickaxe'] = reserve + 2
        initial_iron = world.pick_uses['iron_pickaxe']
        state.set_inventory(world.inventory())

        work = planner.choose(state).skill
        self.assertIsInstance(work, MineDiamond)
        drive(work, ex, state)

        self.assertCountEqual(world.dug_with, [
            (head, 'deepslate', False, 'stone_pickaxe'),
            (landing, 'deepslate', False, 'stone_pickaxe'),
            (ore, 'deepslate_diamond_ore', True, 'iron_pickaxe'),
        ])
        self.assertEqual(world.pick_uses, {'iron_pickaxe': initial_iron - 1, 'stone_pickaxe': reserve})
        self.assertIn(('move_to', (0.5, float(world.y), -0.5)), actions(world))
        self.assertEqual(state.get_sealed_shelter()['mine_cells'][landing], root)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(state.count('diamond'), 4)

    def test_collect_only_cannot_leave_sealed_mine_for_ready_lease(self):
        world = MineWorld()
        ex, state, _ = self.seal(world)
        station = (2, world.y, 0)
        world.blocks[station] = 'furnace'
        book = lease_book_for(state)
        lease = book.register_lease(station, input_item='raw_iron', count=1, consumer=SmeltIron.name,
                                    ready_at=0)
        self.assertTrue(has_ready_iron_lease(state))
        skill = SmeltIron(collect_only=True)
        self.assertFalse(skill.can_start(state))
        world.calls.clear()
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(world.calls, [])
        self.assertIs(book.get_lease(station), lease)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_sealed_mine_wakes_to_take_field_iron_from_inside_wall(self):
        world = MineWorld(y=17)
        world.items.pop('bread')
        world.st.update(health=13.2, food=13)
        station = (0, world.y, -1)
        world.blocks[station] = 'furnace'
        ex, state, planner = self.seal(world)
        book = lease_book_for(state)
        now = monotonic()
        lease = book.register_lease(station, input_item='raw_iron', count=1,
                                    consumer=SmeltIron.name, ready_at=now + 2)
        self.assertNotIn('furnace', state.get_sealed_shelter().get('work_stations', {}))
        self.assertNotEqual(planner.choose(state).skill.name, 'smelt_shelter_iron')
        wait = NightShelter(max_wait_s=4)
        wait.work_ready = planner._shelter_work_ready
        world.calls.clear()

        def take_iron(world, *, target, ops, stop_on):
            self.assertEqual(target, {'pos': list(station)})
            self.assertEqual(ops, [{'op': 'take', 'from': 'output', 'item': 'iron_ingot', 'count': 1}])
            world.items['iron_ingot'] = 1
            return {'done': [{'op': 'take', 'took': {'iron_ingot': 1}, 'from': 'output'}]}

        world.queue('window_view', {'window': 'furnace', 'sections': {
            'input': [], 'fuel': [], 'output': [{'name': 'iron_ingot', 'count': 1}],
        }})
        world.queue('window_act', take_iron)

        def sleep(seconds):
            nonlocal now
            now += seconds

        with patch('mcagent.skills.night_shelter.time.monotonic', lambda: now), \
                patch('mcagent.skills.shelter_work.monotonic', lambda: now), \
                patch('mcagent.skills.night_shelter.time.sleep', sleep):
            drive(wait._wait_inside(ex, state), ex, state, max_steps=5)
            self.assertEqual(now, lease.ready_at)
            skill = planner.choose(state).skill
            self.assertEqual(skill.name, 'smelt_shelter_iron')
            drive(skill, ex, state)
        self.assertEqual(state.count('iron_ingot'), 1)
        self.assertIsNone(book.get_lease(station))
        self.assertEqual(actions(world), [])
        self.assertTrue(state.is_in_sealed_shelter())
        world.assert_exhausted()

    def test_sealed_mine_does_not_try_adjacent_lease_behind_plug(self):
        world = MineWorld()
        ex, state, planner = self.seal(world)
        station = (2, world.y, 0)
        world.blocks[station] = 'furnace'
        book = lease_book_for(state)
        lease = book.register_lease(station, input_item='raw_iron', count=1,
                                    consumer=SmeltIron.name, ready_at=0)
        self.assertNotEqual(planner.choose(state).skill.name, 'smelt_shelter_iron')
        self.assertIs(book.get_lease(station), lease)

    def test_sealed_mine_eats_before_cutting_or_waits_if_rations_are_gone(self):
        world = MineWorld()
        _, state, planner = self.seal(world)
        world.st.update(health=20, food=16)
        state.refresh_status(world, max_age_s=0)
        self.assertEqual(planner.choose(state).skill.name, 'eat_food')
        world.st.update(health=10, food=13)
        state.refresh_status(world, max_age_s=0)
        self.assertEqual(planner.choose(state).skill.name, 'eat_food')
        world.st.update(food=7)
        state.refresh_status(world, max_age_s=0)
        world.items.pop('bread')
        state.set_inventory(world.inventory())
        self.assertEqual(planner.choose(state).skill.name, 'night_shelter')
        self.assertTrue(state.is_in_sealed_shelter())

    def test_full_health_and_food_without_rations_dispatches_diamond_in_sealed_scope(self):
        world = MineWorld(y=-54, pick='iron_pickaxe')
        world.items.pop('bread')
        world.items['diamond'] = 3
        world.st.update(health=20, food=20, is_day=True, time_of_day=6000)
        world.blocks[0, world.y + 1, -1] = 'deepslate_diamond_ore'
        ex, state = world.underground_session()
        planner = RulePlanner()
        failed = MineDiamond()
        error = EnvBlocked('未找到可达钻石', missing_predicate='reachable_diamond',
                           searched_volume='白天探矿范围', wake_on='cooldown', retry_after_s=600)
        planner.record_environment_block(failed, error, state)
        failed.mark_failed(cooldown_s=600)
        self.assertIs(planner.environment_block(failed.goal), error)
        self.assertTrue(failed.is_cooling(state))

        world.st.update(is_day=False, time_of_day=12630)
        state.refresh_status(world, max_age_s=0)
        self.dispatch_seal(planner, ex, state)
        work = planner.choose(state).skill
        self.assertIsInstance(work, MineDiamond)
        site_scope = work.cooldown_key(state)
        self.assertNotEqual(site_scope, failed.goal)
        self.assertFalse(work.is_cooling(state))
        drive(work, ex, state)

        self.assertEqual(work.attempted_scope, site_scope)
        self.assertEqual(state.count('diamond'), 4)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertTrue(failed.is_cooling())
        self.assertIs(planner.environment_block(failed.goal), error)

        work.mark_failed(cooldown_s=600)
        self.assertTrue(MineDiamond().is_cooling(state))
        self.assertNotIsInstance(planner.choose(state).skill, MineDiamond)

    def test_new_breach_is_plugged_before_any_other_cut_or_step(self):
        for hazard in ('cave_air', 'water', 'lava'):
            with self.subTest(hazard=hazard):
                world = MineWorld()
                ex, state, planner = self.seal(world)
                breach = (0, 13, -1)
                original = world.dig

                def surprise(pos, collect=True, *, tool=None, stop_on=None):
                    result = original(pos, collect=collect, tool=tool, stop_on=stop_on)
                    if tuple(pos) == breach:
                        world.blocks[0, 13, -2] = hazard
                    return result

                world.dig = surprise
                drive(planner.choose(state).skill, ex, state)
                writes = actions(world)
                cut_index = writes.index(('dig', breach))
                self.assertEqual(writes[cut_index + 1], ('place', breach))
                self.assertEqual(world.blocks[breach], 'cobblestone')
                self.assertTrue(state.is_in_sealed_shelter())

    def test_unrepairable_opening_reopens_ascent_without_more_branch_actions(self):
        world = MineWorld()
        ex, state, planner = self.seal(world)
        breach = (0, 13, -1)
        original = world.dig

        def surprise(pos, collect=True, *, tool=None, stop_on=None):
            result = original(pos, collect=collect, tool=tool, stop_on=stop_on)
            if tuple(pos) == breach:
                world.blocks[0, 13, -2] = 'lava'
            return result

        world.dig = surprise
        world.queue('place', ApiError('protected_region'))
        with self.assertRaises(Replan):
            drive(planner.choose(state).skill, ex, state)
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertEqual(actions(world)[-2:], [('dig', breach), ('place', breach)])
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual(actions(world)[-2:], [('dig', (-1, 13, 0)), ('dig', (-1, 12, 0))])
        self.assertEqual(planner.choose(state).skill.name, 'return_to_surface')

    def test_stair_seals_an_ascending_and_descending_one_block_face(self):
        world = MineWorld()
        y = world.y
        world.blocks[-1, y, 0] = 'stone'
        world.blocks[1, y + 1, 0] = 'stone'
        del world.blocks[-1, y + 2, 0], world.blocks[1, y - 1, 0]
        ex, state = world.underground_session()
        memo_for(state).set_mine_shaft((-2, y + 2, 0), lowest_pos=(1, y - 1, 0), route=(
            (-2, y + 2, 0), (-1, y + 1, 0), (0, y, 0), (1, y - 1, 0),
        ))
        drive(RulePlanner().choose(state).skill, ex, state)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(set(actions(world)), {('place', (-1, y + 1, 0)), ('place', (1, y, 0))})
        self.assertEqual(memo_for(state).mine_shelter_exit(state.world_scope(), (0, y, 0)), ((-1, y + 1, 0),))

    def test_no_cobble_or_nearby_hostile_uses_existing_retreat(self):
        for cobble, hostile in ((0, None), (8, {'name': 'zombie', 'dist': 11.0})):
            with self.subTest(cobble=cobble):
                world = MineWorld(cobble=cobble)
                world.st['nearest_hostile'] = hostile
                _, state = world.underground_session()
                choice = RulePlanner().choose(state)
                self.assertEqual(choice.skill.name, 'return_to_surface')
                self.assertFalse(state.is_in_sealed_shelter())
                self.assertEqual(actions(world), [])

    def test_daylight_diamond_reopens_mine_shelter_before_mining(self):
        world = MineWorld(y=-58, pick='iron_pickaxe')
        ore = (0, world.y + 1, -1)
        world.blocks[ore] = 'deepslate_diamond_ore'
        ex, state, _ = self.seal(world)
        seals = [(x, h, 0) for x in (-1, 1) for h in (world.y, world.y + 1)]
        world.calls.clear()
        world.st.update(is_day=True, time_of_day=0)
        state.refresh_status(world, max_age_s=0)

        drive(MineDiamond(count=1).run(ex, state), ex)

        writes = actions(world)
        self.assertCountEqual(writes[:len(seals)], [('dig', cell) for cell in seals])
        self.assertIn(('dig', ore), writes[len(seals):])
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(state.count('diamond'), 1)
