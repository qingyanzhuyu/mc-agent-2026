import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import _roadside_structure_blocks
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.loop.night_mine_work import mine_supply_candidates
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates, validate_objective
from mcagent.runtime import Replan
from mcagent.skills import base
from mcagent.skills.t2_overworld import SummonIronGolem
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage2_overworld import OverworldTestWorld, _flat_floor

_GOLEM = 'summon_iron_golem'
_NETHER = 'enter_the_nether'
_LEDGER = tuple(GOAL_MAP[gid] for gid in ('smelt_iron', 'mine_diamond', _NETHER, _GOLEM))
_DONE = {'minecraft:story/smelt_iron', 'minecraft:story/iron_tools', 'minecraft:story/form_obsidian'}
_DIAMOND = 'minecraft:story/mine_diamond'


class IronGolemPriorityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def _world(self, **items):
        world = OverworldTestWorld(blocks=_flat_floor(), items={
            'iron_pickaxe': 1, 'shield': 1, 'iron_helmet': 1, 'bucket': 1, 'crafting_table': 1,
            'flint_and_steel': 1, 'obsidian': 10, 'cooked_beef': 16, 'cobblestone': 64, **items,
        })
        world.st['is_day'] = True
        return world

    def _check_before_nether(self, state, completed, *, ledger=_LEDGER):
        ranked = rank_actionable_goals(state, ledger, completed_advs=completed)
        self.assertEqual([step.root_goal.id for step in ranked[:2]], [_GOLEM, _NETHER])
        self.assertEqual([step.id for step in ranked[0].chain], [_GOLEM])
        candidates, suspended = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
        self.assertEqual(candidates[0].goal_id, _GOLEM)
        self.assertTrue(candidates[0].prereqs_met)
        self.assertIn(_NETHER, {candidate.goal_id for candidate in suspended})

    def test_post_diamond_opportunity_precedes_nether_in_both_planners(self):
        for gear, advancement in (
            ({'iron_ingot': 36}, {_DIAMOND}),
            ({'diamond_boots': 1, 'iron_pickaxe': 0, 'stone_pickaxe': 1, 'iron_ingot': 39}, set()),
        ):
            with self.subTest(gear=gear):
                _, state = self._world(carved_pumpkin=1, **gear).session()
                self._check_before_nether(state, _DONE | advancement)

    def test_runtime_diamond_advancement_is_enough_without_a_diamond_in_bag(self):
        _, state = self._world(iron_ingot=36, carved_pumpkin=1).session()
        state.completed_advancements.add(_DIAMOND)
        self._check_before_nether(state, _DONE, ledger=(GOAL_MAP[_GOLEM], GOAL_MAP[_NETHER]))

    def test_funded_golem_still_precedes_ready_portal_cast(self):
        _, state = self._world(iron_ingot=36, carved_pumpkin=1, obsidian=0,
                               water_bucket=1, lava_bucket=1).session()
        completed = _DONE | {_DIAMOND}
        ranked = rank_actionable_goals(state, _LEDGER, completed_advs=completed)
        self.assertEqual([step.step_goal.id for step in ranked[:2]], [_GOLEM, _NETHER])
        candidates, _ = collect_objective_candidates(state, ledger=_LEDGER, completed_advs=completed)
        self.assertEqual(candidates[0].goal_id, _GOLEM)

    def test_diamond_gear_allows_funded_golem_through_first_iron_gate(self):
        _, state = self._world(iron_block=4, carved_pumpkin=1, diamond_sword=1,
                               iron_pickaxe=0, stone_pickaxe=1).session()
        rules = RulePlanner(gate_first_iron=True, gate_campaign_tiers=True)
        self.assertTrue(rules.first_iron_rush(state))
        self.assertNotIn(_GOLEM, rules.first_iron_exclusions(state))
        self.assertIn(_GOLEM, {step.step_goal.id for step in rules._rank(state)})

    def test_night_mine_does_not_request_iron_for_unfunded_golem(self):
        _, state = self._world(iron_ingot=20, pumpkin=1, shears=1).session()
        rules = RulePlanner(ledger=_LEDGER)
        rules.completed_advancements.update(_DONE | {_DIAMOND})
        jobs = list(mine_supply_candidates(rules, state, {'kind': 'mine_shelter'}))
        self.assertNotIn(_GOLEM, {goal for goal, _, _ in jobs})

    def test_known_pumpkin_discovered_on_radar_then_harvested(self):
        world = self._world(iron_block=4, shears=1)
        world.instant_golem = True
        pos = (4, 64, 0)
        world.blocks[pos] = 'pumpkin'
        ex, state = world.session()
        _, secondary = _roadside_structure_blocks('overworld')
        scan = world.find_blocks(types=tuple(secondary), radius=16)
        memo_for(state).ingest_find_blocks(scan, radar_tags=secondary)
        self._check_before_nether(state, _DONE | {_DIAMOND})
        drive(SummonIronGolem(), ex, state)
        self.assertNotIn(pos, world.blocks)
        self.assertEqual(memo_for(state).query('pumpkin'), [])
        self.assertEqual(state.count('iron_block'), 0)

    def test_no_golem_or_smelting_chain_when_short_or_pre_diamond(self):
        for items, completed in (
            ({'iron_ingot': 20, 'pumpkin': 1}, {_DIAMOND}),
            ({'iron_ingot': 36, 'carved_pumpkin': 1}, _DONE),
            ({'iron_ingot': 36, 'pumpkin': 1}, _DONE | {_DIAMOND}),  # Not enough for shears.
            ({'iron_ingot': 36}, _DONE | {_DIAMOND}),
            ({'iron_ingot': 36, 'carved_pumpkin': 1, 'bucket': 0}, _DONE | {_DIAMOND}),
        ):
            with self.subTest(items=items, completed=completed):
                _, state = self._world(**items).session()
                ranked = rank_actionable_goals(state, _LEDGER, completed_advs=completed)
                self.assertNotIn(_GOLEM, [step.root_goal.id for step in ranked])
                ok, _ = validate_objective({'goal_id': _GOLEM}, state, ledger=_LEDGER, completed_advs=completed)
                self.assertFalse(ok)
                focused = RulePlanner(ledger=_LEDGER, target_goal=_GOLEM)
                focused.completed_advancements.update(completed)
                skill, _ = focused.expand_objective_skill(state)
                self.assertIsNone(skill)


class IronGolemBuildTests(unittest.TestCase):
    def test_carves_with_crafted_shears_then_places_full_t_before_head(self):
        world = OverworldTestWorld(blocks=_flat_floor(), items={
            'iron_block': 4, 'iron_ingot': 2, 'pumpkin': 1, 'iron_pickaxe': 1,
            'shield': 1, 'bucket': 1, 'iron_helmet': 1,
        })
        world.instant_golem = True
        ex, state = world.session()
        drive(SummonIronGolem(), ex, state)
        actions = [(name, args) for name, args in world.calls if name in {'craft', 'place', 'interact', 'dig'}]
        self.assertEqual([(name, args.get('item')) for name, args in actions], [
            ('craft', 'shears'), ('place', 'pumpkin'), ('interact', 'shears'), ('dig', None),
            *([('place', 'iron_block')] * 4), ('place', 'carved_pumpkin'),
        ])
        x, y, z = actions[4][1]['pos']
        self.assertEqual(actions[5][1]['pos'], [x, y + 1, z])
        self.assertEqual(actions[-1][1]['pos'], [x, y + 2, z])
        arms = {tuple(args['pos']) for _, args in actions[6:8]}
        self.assertIn(arms, ({(x - 1, y + 1, z), (x + 1, y + 1, z)},
                             {(x, y + 1, z - 1), (x, y + 1, z + 1)}))

    def test_interrupted_pumpkin_placement_does_not_start_carving(self):
        class InterruptedPlacement(OverworldTestWorld):
            def place(self, item, pos=None, *, stop_on=None):
                if item == 'pumpkin' and stop_on == ('hurt', 'death'):
                    return {'interrupted_by': 'hurt'}
                return super().place(item, pos=pos, stop_on=stop_on)

        world = InterruptedPlacement(blocks=_flat_floor(), items={
            'iron_block': 4, 'pumpkin': 1, 'shears': 1, 'stone_pickaxe': 1,
        })
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, '放置中断'):
            drive(SummonIronGolem(), ex, state)
        self.assertNotIn('interact', ex.acts)
        self.assertEqual(state.count('iron_block'), 4)
        self.assertEqual(state.count('pumpkin'), 1)

    def test_reclaims_only_own_blocks_after_failed_arm_or_head(self):
        for fail_on in (3, 5):
            class PlacementFailure(OverworldTestWorld):
                def place(self, item, pos=None, *, stop_on=None):
                    if 1 + sum(op == 'place' for op, _ in self.calls) == fail_on:
                        raise ApiError('protected_region', 'test placement rejected')
                    return super().place(item, pos=pos, stop_on=stop_on)

            with self.subTest(fail_on=fail_on):
                blocks = _flat_floor()
                natural = (4, 64, 4)
                blocks[natural] = 'iron_block'
                world = PlacementFailure(blocks=blocks, items={
                    'iron_block': 4, 'carved_pumpkin': 1, 'stone_pickaxe': 1,
                })
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(SummonIronGolem(), ex, state)
                placed = [args['pos'] for op, args in world.calls if op == 'place']
                dug = [args['pos'] for op, args in world.calls if op == 'dig']
                self.assertEqual(dug, placed[::-1])
                self.assertEqual(world.blocks, blocks)
                self.assertEqual(state.count('iron_block'), 4)
                self.assertEqual(state.count('carved_pumpkin'), 1)

    def test_unconsumed_complete_build_is_not_success(self):
        world = OverworldTestWorld(blocks=_flat_floor(), items={
            'iron_block': 4, 'carved_pumpkin': 1, 'stone_pickaxe': 1,
        })
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(SummonIronGolem(), ex, state)
        self.assertEqual(state.count('iron_block'), 4)
        self.assertEqual(state.count('carved_pumpkin'), 1)

    def test_server_place_failed_after_pattern_consumed_is_success(self):
        class ImmediateSpawnWorld(OverworldTestWorld):
            def place(self, item, pos=None, *, stop_on=None):
                receipt = super().place(item, pos=pos, stop_on=stop_on)
                if item == 'carved_pumpkin':
                    raise ApiError('place_failed', 'head disappeared on placement')
                return receipt

        world = ImmediateSpawnWorld(blocks=_flat_floor(), items={
            'iron_block': 4, 'carved_pumpkin': 1, 'stone_pickaxe': 1,
        })
        world.instant_golem = True
        ex, state = world.session()
        skill = SummonIronGolem()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), '')
        self.assertNotIn('dig', ex.acts)

    def test_no_worksite_leaves_ingots_unspent(self):
        blocks = _flat_floor(-1, 1, -1, 1)
        blocks[(1, 64, 0)] = 'crafting_table'
        world = OverworldTestWorld(blocks=blocks, items={
            'iron_ingot': 36, 'carved_pumpkin': 1, 'iron_pickaxe': 1,
            'shield': 1, 'bucket': 1, 'iron_helmet': 1,
        })
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, '3×3'):
            drive(SummonIronGolem(), ex, state)
        self.assertEqual(state.count('iron_ingot'), 36)
        self.assertEqual(state.count('iron_block'), 0)
