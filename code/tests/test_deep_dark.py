"""Route, vibration and pursuit contracts in an offline mining world."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.runtime import Replan
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.skills.deep_dark import AVOID_GOAL, _NoRoute, _Trip
from mcagent.skills import deep_dark
from mcagent.skills.landmark_nav import goto_known_landmark_or_biome
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.t2_overworld import BiomeQuickAction
from mcagent.skills.t3_biomes import KillNearSculkCatalyst
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_stage2_t3_biomes import BiomeWorld
from test_diamond import DiamondWorld, IRON, ORE, START, _dig, _equip


Y = -50


class MiningWorld(BiomeWorld):
    def __init__(self, *, blocks=None, entities=(), hp=20, y=Y):
        floor = {(x, y - 1, z): "stone" for x in range(-2, 46) for z in range(-2, 3)}
        floor.update(blocks or {})
        super().__init__(pos=(0.5, y, 0.5), blocks=floor, entities=entities, hp=hp,
                         items={"stone_pickaxe": 1, "cobblestone": 8, "iron_sword": 1})
        self.moves = []
        self.edits = []
        self.event_log = []
        self.attack_positions = []
        self.follow = False

    def session(self):
        ex, state = super().session()
        remember_underground(state)
        return ex, state

    def status(self, timeout=10):
        st = super().status(timeout)
        mobs = [e for e in self.entities if e["type"] == "hostile" and math.dist(st["pos"], e["pos"]) <= 24]
        if mobs:
            nearest = min(mobs, key=lambda e: math.dist(st["pos"], e["pos"]))
            st["nearest_hostile"] = {"id": nearest["id"], "name": nearest["name"],
                                     "dist": math.dist(st["pos"], nearest["pos"])}
        return st

    def move_to(self, *args, **kwargs):
        before = list(self.st["pos"])
        result = super().move_to(*args, **kwargs)
        self.moves.append((list(result["pos"]), self.st["sneaking"]))
        if self.follow and result["pos"][0] > before[0]:
            mob = self.entities[0]["pos"]
            # Script a following target; no simulated combat/pathfinder physics.
            mob[0] = min(result["pos"][0] - 2.5, mob[0] + 1.5)
        return result

    def dig(self, pos, *args, **kwargs):
        self.edits.append(("dig", tuple(pos), list(self.st["pos"]), self.st["sneaking"]))
        return super().dig(pos, *args, **kwargs)

    def place(self, item, pos=None, **kwargs):
        self.edits.append(("place", tuple(pos), list(self.st["pos"]), self.st["sneaking"]))
        return super().place(item, pos, **kwargs)

    def events(self, since=0, limit=100):
        return {"events": [e for e in self.event_log if e["seq"] > since],
                "last_seq": len(self.event_log)}

    def attack(self, entity_id, *args, chase=None, weapon=None, **kwargs):
        self.attack_positions.append((list(self.entities[0]["pos"]), chase))
        return super().attack(entity_id, *args, **kwargs)


class DeepDarkTests(unittest.TestCase):
    def test_planner_passes_side_opportunity_and_mining_resumes_at_original_face(self):
        sx, sy, _ = START
        sensor = (6, int(sy), 0)
        floor = {(x, int(sy) - 1, 0): "stone" for x in range(3)}
        world = DiamondWorld(items={"diamond": 3, IRON: 1}, picks={IRON: 60},
                             blocks={**floor, ORE: "diamond_ore", sensor: "sculk_sensor"},
                             exposed=(ORE, sensor))
        world.queue("get_entities", *({"entities": []} for _ in range(5)))
        world.queue("equip", _equip)
        world.queue("dig", _dig("diamond"))
        ex, state = world.session()
        remember_underground(state)
        chosen = RulePlanner()._gate_surface_dispatch(state, PlanDecision(MineDiamond(count=4), "rule", "diamond"))
        drive(chosen.skill, ex, state)
        self.assertEqual(state.count("diamond"), 4)
        self.assertEqual(state.pos, list(START))
        self.assertIn(sensor, memo_for(state).landmarks("sculk_sensor"))
        moves = [data["pos"][0] for name, data in world.calls if name == "move_to"]
        self.assertEqual(moves, [sx + 1, sx + 2, sx + 1, sx])

    def test_registered_anchor_thirty_blocks_away_cuts_a_same_level_branch(self):
        world = MiningWorld(blocks={(1, Y, 0): "stone", (1, Y + 1, 0): "stone",
                                    (30, Y, 0): "sculk_sensor"})
        ex, state = world.session()
        memo_for(state).record_landmark("deep_dark", (30, Y, 0))
        with patch("mcagent.skills.t2_overworld._scan_req_or_landmark") as surface:
            drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
        surface.assert_not_called()
        self.assertEqual({edit[1] for edit in world.edits}, {(1, Y, 0), (1, Y + 1, 0)})
        self.assertTrue(all(pos[1] == Y for pos, _ in world.moves))
        self.assertTrue(any(pos[0] > 22 and sneaking for pos, sneaking in world.moves))
        self.assertTrue(all(sneaking for pos, sneaking in world.moves if 14.5 <= pos[0]))
        self.assertEqual(state.pos, [0.5, Y, 0.5])

    def test_cross_layer_approach_rescans_with_local_cutting_disabled(self):
        anchor = (56, -42, 0)
        route = tuple((x, 10 - x, 0) for x in range(53))
        blocks = {(x, y - 1, z): "stone" for x, y, z in route}
        blocks.update({(x, -43, 0): "stone" for x in range(53, 56)})
        world = BiomeWorld(pos=(0.5, 10, 0.5), blocks={**blocks, anchor: "sculk_sensor"})
        ex, state = world.session()
        remember_underground(state)
        memo = memo_for(state)
        memo.record_landmark("deep_dark", anchor, meta={"access_route": route, "access_complete": True})

        with patch.object(deep_dark, "goto_known_landmark_or_biome", wraps=goto_known_landmark_or_biome) as nav:
            steps = drive(deep_dark.underground_trip(
                ex, state, AVOID_GOAL, radius=32, cut_allowed=lambda: False,
            ), ex)

        self.assertEqual(nav.call_args.kwargs["max_distance"], 96)
        self.assertEqual(nav.call_args.kwargs["only_anchor"], anchor)
        self.assertIn(anchor, memo.landmarks("sculk_sensor"))
        self.assertTrue(any(step.get("sneak") is True for step in steps))
        self.assertEqual(state.pos, [52.5, -42, 0.5])
        self.assertNotIn("dig", ex.acts)

    def test_lower_sensor_cuts_one_step_then_sneaks_through_and_retraces(self):
        # The first cut must stay outside 8 m; an existing second step enters the quiet zone.
        world = MiningWorld(y=-34, blocks={
            (-1, -33, 0): "stone", (-1, -34, 0): "stone", (-1, -36, 0): "stone",
            (-2, -35, 0): "air",
            **{(x, -37, 0): "stone" for x in (-2, -3, -4)},
            (-9, -38, 0): "sculk_sensor",
        })
        ex, state = world.session()
        drive(BiomeQuickAction(action="avoid_vibration"), ex, state)

        self.assertEqual([(kind, pos) for kind, pos, _, _ in world.edits],
                         [("dig", (-1, y, 0)) for y in (-33, -34, -35)])
        cells = [tuple(map(math.floor, pos)) for pos, _ in world.moves]
        self.assertEqual(cells, [(-1, -35, 0), (-2, -36, 0), (-3, -36, 0), (-4, -36, 0),
                                 (-3, -36, 0), (-2, -36, 0), (-1, -35, 0), (0, -34, 0)])
        self.assertTrue(all(sneaking for _, sneaking in world.moves))
        self.assertEqual(state.pos, [0.5, -34, 0.5])
        self.assertFalse(world.st["sneaking"])

    def test_close_lower_sensor_blocks_excavation_even_with_a_solid_stair_column(self):
        sensor = (-4, -38, 0)
        world = MiningWorld(y=-34, blocks={
            (-1, -33, 0): "stone", (-1, -34, 0): "stone", (-1, -36, 0): "stone",
            (0, -35, -1): "air", (0, -35, 1): "air",  # No supported lateral exit.
            sensor: "sculk_sensor",
        })
        ex, state = world.session()
        trip = _Trip(ex, state, mode=AVOID_GOAL, protected=(), cut_allowed=None, deadline=math.inf)
        st, _, _ = trip.poll()
        with self.assertRaises(_NoRoute):
            drive(trip.advance(st, sensor), ex)
        self.assertEqual(world.edits, [])
        self.assertEqual(world.moves, [])

    def test_newly_exposed_sensor_stops_the_rest_of_the_downhill_cut(self):
        world = MiningWorld(y=-34, blocks={
            (-1, -33, 0): "stone", (-1, -34, 0): "stone", (-1, -36, 0): "stone",
        })
        ex, state = world.session()
        trip = _Trip(ex, state, mode=AVOID_GOAL, protected=(), cut_allowed=None, deadline=math.inf)
        dig = world.dig

        def expose_sensor(*args, **kwargs):
            receipt = dig(*args, **kwargs)
            world.blocks[(-4, -38, 0)] = "sculk_sensor"
            return receipt

        with patch.object(world, "dig", side_effect=expose_sensor), self.assertRaisesRegex(_NoRoute, "贴近幽匿"):
            drive(trip.advance(trip.status(), (-9, -38, 0)), ex)
        self.assertEqual([(kind, pos) for kind, pos, _, _ in world.edits], [("dig", (-1, -33, 0))])
        self.assertEqual(world.moves, [])

    def test_cut_uphill_then_walk_back_through_the_lower_overhead_clearance(self):
        arch, uphill, head = (0, Y + 2, 0), (1, Y + 1, 0), (1, Y + 2, 0)
        world = MiningWorld(blocks={arch: "stone", uphill: "stone", head: "stone", (1, Y, 0): "stone"})
        ex, state = world.session()
        trip = _Trip(ex, state, mode=AVOID_GOAL, protected=(), cut_allowed=None, deadline=math.inf)
        drive(trip.advance(trip.status(), (4, Y + 4, 0)), ex)

        self.assertEqual({(kind, pos) for kind, pos, _, _ in world.edits},
                         {("dig", c) for c in (arch, uphill, head)})
        self.assertTrue(trip.walkable(uphill, (0, Y, 0)))
        drive(trip.retreat(), ex)
        self.assertEqual([pos for pos, _ in world.moves], [[1.5, Y + 1, 0.5], [0.5, Y, 0.5]])
        self.assertEqual(world.blocks[(1, Y, 0)], "stone")

    def test_uphill_cut_rejects_falling_roof_fluid_protected_arch_and_denied_budget(self):
        arch, uphill, head = (0, Y + 2, 0), (1, Y + 1, 0), (1, Y + 2, 0)
        for extra, protected, cut_allowed in (
            ({(0, Y + 3, 0): "gravel"}, (), None),
            ({(0, Y + 2, 1): "water"}, (), None),
            ({}, (arch,), None),
            ({}, (), lambda: False),
        ):
            with self.subTest(extra=extra, protected=protected, cut_allowed=cut_allowed):
                world = MiningWorld(blocks={arch: "stone", uphill: "stone", head: "stone",
                                            (0, Y - 1, -1): "air", (0, Y - 1, 1): "air",
                                            (1, Y, 0): "stone", (1, Y - 1, 0): "air", **extra})
                ex, state = world.session()
                trip = _Trip(ex, state, mode=AVOID_GOAL, protected=protected,
                             cut_allowed=cut_allowed, deadline=math.inf)
                with self.assertRaises(_NoRoute):
                    drive(trip.advance(trip.status(), (4, Y + 4, 0)), ex)
                self.assertEqual(world.edits, [])
                self.assertEqual(world.moves, [])

    def test_sensor_six_blocks_away_walks_two_dry_cells_then_retraces(self):
        world = MiningWorld(blocks={(6, Y, 0): "sculk_sensor"})
        ex, state = world.session()
        drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
        points = [pos for pos, _ in world.moves]
        self.assertEqual(len(points), 4)
        self.assertNotEqual(points[0], points[1])
        self.assertEqual(points[0], points[2])
        self.assertEqual(points[-1], [0.5, Y, 0.5])
        self.assertTrue(all(sneaking for _, sneaking in world.moves))
        self.assertEqual(world.edits, [])
        self.assertFalse(world.st["sneaking"])

    def test_following_zombie_killed_only_inside_catalyst_radius(self):
        world = MiningWorld(blocks={(20, Y, 0): "sculk_catalyst"}, entities=(
            {"id": 1, "name": "zombie", "type": "hostile", "pos": [-2.5, Y, 0.5]},
        ))
        world.follow = True
        ex, state = world.session()
        memo_for(state).record_landmark("sculk_catalyst", (20, Y, 0))
        drive(KillNearSculkCatalyst(), ex, state)
        self.assertEqual(len(world.attack_positions), 1)
        point, chase = world.attack_positions[0]
        self.assertLessEqual(math.dist(point, (20.5, Y + 0.5, 0.5)), 8)
        self.assertIs(chase, False)
        self.assertEqual(world.edits, [])
        self.assertEqual(state.pos, [0.5, Y, 0.5])

    def test_follower_outside_cut_buffer_allows_guarded_horizontal_access(self):
        world = MiningWorld(blocks={(1, Y, 0): "stone", (1, Y + 1, 0): "stone",
                                    (20, Y, 0): "sculk_catalyst"}, entities=(
            {"id": 1, "name": "zombie", "type": "hostile", "pos": [-8.5, Y, 0.5]},
        ))
        world.follow = True
        ex, state = world.session()
        memo_for(state).record_landmark("sculk_catalyst", (20, Y, 0))
        drive(KillNearSculkCatalyst(), ex, state)
        self.assertEqual({edit[1] for edit in world.edits}, {(1, Y, 0), (1, Y + 1, 0)})
        self.assertEqual(len(world.attack_positions), 1)

    def test_no_follower_does_not_dispatch_catalyst_trip(self):
        from mcagent.skills.deep_dark import diamond_opportunity

        for entities in ((), ({"id": 1, "name": "zombie", "type": "hostile", "pos": [-2.5, Y, 0.5]},)):
            with self.subTest(entities=entities):
                world = MiningWorld(blocks={(20, Y, 0): "sculk_catalyst"}, entities=entities)
                ex, state = world.session()
                drive(diamond_opportunity(ex, state, {"kill_mob_near_sculk_catalyst"}), ex)
                self.assertEqual(world.attack_positions, [])
                self.assertEqual(world.edits, [])
                if not entities:
                    self.assertEqual(world.moves, [])
                    self.assertFalse(KillNearSculkCatalyst().can_start(state))

    def test_warden_darkness_or_shriek_retreats_and_seals_then_latches(self):
        for signal in ("warden", "darkness", "shriek", "shrieking"):
            with self.subTest(signal=signal):
                world = MiningWorld(blocks={(1, Y, 0): "stone", (1, Y + 1, 0): "stone",
                                            (18, Y, 0): "sculk_sensor"})

                def alarm(w, pos):
                    if pos[0] != 3.5:
                        return
                    if signal == "warden":
                        w.entities[:] = [{"id": 2, "name": "warden", "type": "hostile", "pos": [30.5, Y, 0.5]}]
                    elif signal == "darkness":
                        w.st["effects"] = [{"name": "darkness", "duration_s": 12}]
                    elif signal == "shriek":
                        w.event_log[:] = [{"type": "shriek", "seq": 1}]
                    else:
                        w.blocks[(16, Y, 0)] = "sculk_shrieker"

                world.on_move = alarm
                if signal == "shrieking":
                    get_block = world.get_block
                    world.get_block = lambda pos: ({"name": "sculk_shrieker", "properties": {"shrieking": True}}
                                                   if tuple(pos) == (16, Y, 0) and tuple(pos) in world.blocks
                                                   else get_block(pos))
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, "撤"):
                    drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
                self.assertEqual([pos[0] for pos, _ in world.moves[-3:]], [2.5, 1.5, 0.5])
                self.assertTrue(all(sneaking for _, sneaking in world.moves[-3:]))
                self.assertEqual(world.blocks[(1, Y, 0)], "cobblestone")
                self.assertEqual(world.blocks[(1, Y + 1, 0)], "cobblestone")
                before = ex.acts.copy()
                world.entities.clear()
                world.st["effects"] = []
                with self.assertRaises(Replan):
                    drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
                self.assertEqual(ex.acts, before)
                self.assertFalse(world.st["sneaking"])

    def test_shrieker_blocks_edits_and_cannot_be_used_as_support(self):
        world = MiningWorld(blocks={(1, Y - 1, 0): "sculk_shrieker", (1, Y, 0): "stone",
                                    (1, Y + 1, 0): "stone", (6, Y, 0): "sculk_sensor"})
        ex, state = world.session()
        drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
        self.assertEqual(world.edits, [])
        self.assertNotIn((1, Y, 0), [tuple(map(math.floor, pos)) for pos, _ in world.moves])
        self.assertIn((1, Y - 1, 0), memo_for(state).landmarks("sculk_shrieker"))
        self.assertIn((6, Y, 0), memo_for(state).landmarks("sculk_sensor"))

    def test_below_ten_health_does_not_enter(self):
        for skill in (BiomeQuickAction(action="avoid_vibration"), KillNearSculkCatalyst()):
            world = MiningWorld(hp=9.9, blocks={(6, Y, 0): "sculk_sensor", (7, Y, 0): "sculk_catalyst"})
            ex, state = world.session()
            with self.assertRaises(Replan):
                drive(skill, ex, state)
            self.assertEqual(ex.acts, [])
