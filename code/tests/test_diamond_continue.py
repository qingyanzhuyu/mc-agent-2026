import unittest
from math import dist
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked
from mcagent.skills.base import _COOLDOWN, rec
from mcagent.skills.diamond import MineDiamond, _ensure_ore_space, pending_diamond_retry, protects_diamond_trip
from mcagent.skills.mine_shaft import cool_shaft_entry, saved_shaft_route
from mcagent.skills.night_mine_entry import NightMineEntry, pending_night_diamond
from mcagent.skills.sightline import block_cell, foot_center
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_client_get_section import bind_sections
from tests.test_diamond import CUTS, IRON, STAIR, START, STONE, PackedDiamondWorld, ProspectWorld, _dig
from tests.test_loop_soak import RichGridWorld
from tests.test_night_mine_entry import _SurfaceWorld
from tests.test_underground_night import actions


class DiamondContinuationTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def test_depth_protects_current_trip_even_while_retracing_to_the_entry(self):
        world = PackedDiamondWorld(free_slots=3, items={IRON: 1}, picks={IRON: 250})
        ex, state = world.session()
        entry = (-23, 64, 0)
        memo_for(state).set_mine_shaft(entry, lowest_pos=(0, -40, 0), heading=(1, 0))
        mine = MineDiamond(count=4)
        world.st['pos'] = foot_center((0, -40, 0))
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(protects_diamond_trip(state, mine))
        world.st['pos'] = foot_center((-12, 20, 0))
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(protects_diamond_trip(state, mine))
        world.st['pos'] = foot_center(entry)
        state.refresh_status(ex.client, max_age_s=0)
        self.assertFalse(protects_diamond_trip(state, mine))

    def test_engine_defers_side_trip_review_until_shaft_return_but_obeys_budget(self):
        for review in ('side_trip_core_resumed', 'side_trip_timeout'):
            with self.subTest(review=review):
                moves = []
                entry = (3, 64, 0)
                world = RichGridWorld(pos=(0.5, -40.0, 0.5),
                                      blocks={(0, -41, 0): 'stone', (1, -41, 0): 'stone', (3, 63, 0): 'stone'},
                                      items={IRON: 1})
                world.st.update(on_ground=True, dimension='overworld', is_day=True)
                ex, state = world.session()
                memo_for(state).set_mine_shaft(entry, lowest_pos=(0, -40, 0))
                mine = MineDiamond(count=1)
                planner = CampaignPlanner(ledger=())
                choice = PlanDecision(mine, 'rule', 'diamond underway',
                                      objective=Objective('obtain_armor', 120, side_trip_core_floor=1.0))

                def mining(_skill, ex, state):
                    moves.append('deep')
                    yield rec('move_to', ex.move_to(pos=(1.5, -40.0, 0.5), rng=0))
                    moves.append('return')
                    yield rec('move_to', ex.move_to(pos=foot_center(entry), rng=0))
                    moves.append('past entry')

                with (patch.object(MineDiamond, 'run', mining),
                      patch.object(planner, 'select', side_effect=(
                          choice, PlanDecision(None, 'idle', 'done', stop_episode=True),
                      )),
                      patch.object(planner, 'side_trip_interrupt', side_effect=(None, review, review))):
                    MainLoop(
                        world, state, ex, planner,
                        config=LoopConfig(max_steps=10, max_seconds=3, enable_monitor=False, idle_sleep_s=0),
                        log=lambda *_: None,
                    ).run()
                self.assertEqual(moves, ['deep', 'return'] if review == 'side_trip_core_resumed' else ['deep'])

    def test_almost_full_deep_bag_throws_junk_but_keeps_seal_and_iron(self):
        world = PackedDiamondWorld(free_slots=1, items={IRON: 1, 'cobblestone': 8,
                                  'cobbled_deepslate': 64, 'dirt': 16, 'raw_iron': 12, 'tuff': 3})
        ex, state = world.session()
        start = tuple(state.pos)
        drive(_ensure_ore_space(ex, state, 'diamond', shaft_local=True), ex)
        self.assertEqual((state.count('tuff'), state.count('raw_iron'), state.count('cobblestone'),
                          state.count('cobbled_deepslate'), state.count('dirt')), (0, 12, 8, 64, 16))
        self.assertEqual(tuple(state.pos), start)
        self.assertNotIn('move_to', ex.acts)

    def test_deep_side_iron_is_credited_to_inventory_and_shared_ore_memo(self):
        iron, diamond = (1, -53, 1), (2, -53, 0)
        world = ProspectWorld(
            start=START, blocks={**dict.fromkeys(CUTS, 'deepslate'), (1, -55, 0): 'deepslate',
                                 (1, -55, 1): 'deepslate', iron: 'iron_ore', diamond: 'deepslate_diamond_ore'},
            exposures={STAIR: (diamond,)}, side_drops={iron: 'raw_iron'},
        )
        world.items[STONE], world.picks[STONE] = 1, 100
        world.exposed.append(iron)
        ex, state = world.session()

        drive(MineDiamond(count=1), ex, state)

        self.assertEqual((state.count('raw_iron'), state.count('diamond')), (1, 1))
        self.assertTrue(memo_for(state).is_blocked(iron, category='iron_ore'))

    def test_full_deep_bag_places_and_uses_local_chest_instead_of_going_up(self):
        local = (1, -53, 1)
        world = PackedDiamondWorld(free_slots=0, items={IRON: 1, 'chest': 2, 'raw_copper': 3,
                                  'cobblestone': 12, 'raw_iron': 7},
                                  blocks={(1, -54, 1): 'deepslate', (2, 64, 0): 'chest'})
        world.st.update(is_day=True, on_ground=True, time_of_day=3000)
        ex, state = world.session()
        memo_for(state).record_station('chest', (2, 64, 0), dimension='overworld')
        stored = {}

        def place(world, *, item, pos, **kwargs):
            self.assertEqual(item, 'chest')
            self.assertEqual(tuple(pos), local)
            world.blocks[tuple(pos)] = item
            world.items[item] -= 1
            return {'placed': item, 'pos': pos}

        def view(world, *, target, **kwargs):
            self.assertEqual(tuple(target['pos']), local)
            return {'window': 'chest', 'sections': {'container': [
                {'name': item, 'count': qty, 'slot': i} for i, (item, qty) in enumerate(stored.items())
            ]}}

        def put(world, *, target, ops, **kwargs):
            self.assertEqual(len(ops), 1)
            op = ops[0]
            self.assertEqual((op['op'], op['item'], op['count']), ('put', 'raw_copper', 3))
            stored[op['item']] = op['count']
            world.items[op['item']] -= op['count']
            return {**view(world, target=target), 'done': [op]}

        world.queue('place', place)
        world.queue('window_view', view, view)
        world.queue('window_act', put)
        drive(_ensure_ore_space(ex, state, 'diamond', shaft_local=True), ex)
        self.assertEqual((stored, state.count('raw_iron'), state.count('cobblestone')), ({'raw_copper': 3}, 7, 12))
        self.assertTrue(memo_for(state).recent_field_chest(state.pos, dimension='overworld', radius=4))
        self.assertNotIn('move_to', ex.acts)
        world.assert_exhausted()

    def test_danger_abort_saves_deep_tread_and_exposes_exact_retry_count(self):
        ore = (0, -52, 1)
        world = PackedDiamondWorld(free_slots=1, items={IRON: 1, 'tuff': 3}, held=IRON, picks={IRON: 250},
                                  blocks={ore: 'diamond_ore'}, exposed=(ore,))
        ex, state = world.session()
        tip = block_cell(state.pos)
        route = [(tip[0] - 2, tip[1] + 2, tip[2]), (tip[0] - 1, tip[1] + 1, tip[2]), tip]
        for x, y, z in route:
            world.blocks[(x, y - 1, z)] = 'deepslate'
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=tip, heading=(1, 0), route=route)
        mine = MineDiamond(count=3)
        self.assertFalse(mine.step(ex, state))
        self.assertIsNone(pending_diamond_retry(state))
        state.set_safety_intent({'severity': 'urgent', 'kind': 'flee'})
        mine.abort()
        self.assertEqual(saved_shaft_route(memo.get_mine_shaft()), route)
        self.assertEqual(tuple(memo.get_mine_shaft()['heading']), (1, 0))
        self.assertIsNone(pending_diamond_retry(state))
        state.set_safety_intent(None)
        self.assertEqual(pending_diamond_retry(state), 3)
        world.st['pos'] = foot_center(route[0])
        state.refresh_status(ex.client, max_age_s=0)
        world.queue('dig', _dig('diamond'))
        retry = MineDiamond(count=pending_diamond_retry(state))

        def until_pickup():
            while not retry.step(ex, state):
                yield retry.last
                if ore not in world.blocks:
                    return

        try:
            drive(until_pickup(), ex)
        finally:
            retry.abort()
        self.assertEqual(tuple(state.pos), foot_center(tip))
        self.assertTrue(any(block_cell(pos) == tip for op, pos in actions(world) if op == 'move_to'))
        self.assertEqual(world.items['diamond'], 1)
        world.assert_exhausted()
        world.st['dimension'] = 'nether'
        state.refresh_status(ex.client, max_age_s=0)
        self.assertIsNone(pending_diamond_retry(state))

    def _night_shaft(self, *, depth=8):
        class ThreatAtDepth(_SurfaceWorld):
            def status(self, timeout=10):
                st = super().status(timeout)
                if self.hostiles:
                    mob = self.hostiles[0]
                    if (distance := dist(st['pos'], mob['pos'])) <= 12:
                        st['nearest_hostile'] = {**mob, 'dist': distance}
                return st

            def get_entities(self, radius=32, types=None):
                return {'entities': [{**mob, 'dist': distance} for mob in self.hostiles
                                     if (distance := dist(self.st['pos'], mob['pos'])) <= radius]}

        world = ThreatAtDepth(tick=13200)
        world.items[IRON] = 1
        world.pick_uses[IRON] = world.PICK_MAX[IRON]
        world.items['cobblestone'] = 12
        if depth > 8:
            world.blocks.update({(x, y, z): 'stone' for x in range(-3, depth + 17)
                                 for y in range(64 - depth - 2, 53) for z in range(-3, 13)})
        route = world.staircase(3, steps=depth)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        return world, route, ex, state

    def test_night_prefers_remembered_entry_and_only_arms_diamond_after_seal(self):
        world, route, ex, state = self._night_shaft(depth=52)
        x, y, z = route[-1]
        ore = (x, y + 1, z - 1)
        world.blocks[ore] = 'diamond_ore'
        # Beyond eight blocks on the other side of a solid tunnel wall.
        world.hostiles = [{'id': 42, 'name': 'zombie', 'pos': [x + .5, y, z + 9.5]}]
        for h in (y, y + 1):
            world.blocks.pop((x, h, z + 9), None)
        rules = RulePlanner(station_client=world)
        old = MineDiamond(count=1)
        entry = rules._gate_surface_dispatch(state, rules._choose_night_mining_skill(
            state, diamond=(old, 'mine_diamond'),
        )).skill
        self.assertIsInstance(entry, NightMineEntry)
        self.assertIsNone(pending_night_diamond(state))
        drive(entry, ex, state)
        self.assertTrue(state.is_in_sealed_shelter())
        # GridWorld does not bridge write invalidation to a manually bound section view.
        # Observe sections after seal placement, as Client does after invalidating those sections.
        bind_sections(world, state)
        self.assertIn(block_cell(state.pos), route[1:])
        self.assertFalse(any(kind == 'dig' for kind, _ in actions(world)))
        self.assertEqual(pending_night_diamond(state), 1)
        choice = rules._choose_shelter_work(state, state.st, state.get_sealed_shelter())
        self.assertIsInstance(choice.skill, MineDiamond)
        self.assertEqual(choice.skill.args['count'], 1)
        seals = state.get_sealed_shelter()['exit_plan']['seal_cells']
        trace = drive(choice.skill, ex, state)
        walked = [block_cell(step['pos']) for step in trace
                  if step and step.get('reason') == 'remembered_sealed_diamond_tread']
        self.assertEqual(walked[-1], route[-1])
        self.assertEqual(state.count('diamond'), 1)
        self.assertIsNone(pending_night_diamond(state))
        self.assertTrue(all(world.blocks[p] == 'cobblestone' for p in seals))

    def test_unenclosed_old_shaft_does_not_place_or_excavate_new_mine(self):
        world, route, ex, state = self._night_shaft()
        x, y, z = route[-1]
        world.blocks[(x, y, z + 1)] = 'water'
        entry = NightMineEntry.remembered_diamond_entry(state, 1)
        with self.assertRaises(EnvBlocked):
            drive(entry, ex, state)
        self.assertFalse(actions(world))
        self.assertIsNone(pending_night_diamond(state))
        self.assertIsNone(NightMineEntry.remembered_diamond_entry(state, 1))

    def test_night_entry_cooldown_preserves_old_diamond_dispatch(self):
        _, route, _, state = self._night_shaft()
        rules = RulePlanner()
        mine = MineDiamond(count=3)
        cool_shaft_entry(state, route[0], dimension='overworld')
        self.assertIsNone(NightMineEntry.remembered_diamond_entry(state, 3))
        choice = rules._choose_night_mining_skill(state, diamond=(mine, 'mine_diamond'))
        self.assertIs(rules._gate_surface_dispatch(state, choice).skill, mine)
