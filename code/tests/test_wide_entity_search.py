import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills.t2_workstations import TradeVillager
from mcagent.skills.t3_biomes import BoatWithGoat
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_stage2_t3_biomes import BiomeWorld, _flat_floor
from test_stage2_workstations import WorkstationWorld, _merchant_opts


def _goat(x):
    return {"name": "goat", "type": "animal", "id": 51, "pos": [x, 64, 0.5]}


def _scan_radii(world):
    return [args["radius"] for op, args in world.calls if op == "get_entities"]


def _landmark_moves(records):
    return [step["pos"][0] for step in records if step and step.get("landmark")]


class WideEntitySearchTests(unittest.TestCase):
    def test_walks_to_village_outside_both_scans_then_completes_trade(self):
        class MerchantTrackingWorld(WorkstationWorld):
            def get_entities(self, radius=32, types=None):
                self.calls.append(("get_entities", {"radius": radius, "types": types}))
                # Discovery radius cannot make the server track an otherwise untracked entity.
                return super().get_entities(min(radius, 12), types)

        world = MerchantTrackingWorld(
            blocks=_flat_floor(x0=0, x1=155, z0=-4, z1=4), items={"emerald": 5},
            entities=[{"name": "villager", "type": "villager", "id": 101, "pos": [151.5, 64, 0.5]}],
            merchant_options=[_merchant_opts()[2]],
        )
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        memo_for(state).record_landmark("village", (150, 64, 0))

        steps = drive(TradeVillager(radius=32), ex, state)

        self.assertEqual(_scan_radii(world)[:2], [32, 96])
        self.assertGreaterEqual(max(_landmark_moves(steps)), 139.5)
        self.assertEqual(state.count("bread"), 6)

    def test_empty_goat_anchor_cools_before_trying_another(self):
        world = BiomeWorld(blocks=_flat_floor(x0=-44, x1=30, z0=-4, z1=4), items={"oak_boat": 1})
        ex, state = world.session()
        memo = memo_for(state)
        empty, next_site = (15, 64, 0), (-34, 64, 0)
        memo.record_landmark("goat", empty)
        memo.record_landmark("goat", next_site)

        def enter_second_site(world, feet):
            if feet[0] < -26:
                self.assertTrue(memo.is_blocked(empty, category="landmark", error_code="entity_search_empty"))
                if not world.entities:
                    world.entities.append(_goat(-32.5))

        world.on_move = enter_second_site
        steps = drive(BoatWithGoat(radius=32), ex, state)

        moves = _landmark_moves(steps)
        self.assertGreater(moves[0], 10)
        self.assertLess(moves[-1], -26)
        self.assertFalse(memo.is_blocked(next_site, category="landmark"))
        self.assertIn("dismount", ex.acts)

    def test_goat_in_wide_scan_used_without_landmark_detour(self):
        world = BiomeWorld(
            blocks=_flat_floor(x0=0, x1=52, z0=-4, z1=4),
            items={"oak_boat": 1}, entities=[_goat(41.5)],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("snowy_slopes", (-20, 64, 0))

        steps = drive(BoatWithGoat(radius=32), ex, state)

        self.assertEqual(_scan_radii(world)[:2], [32, 96])
        self.assertEqual(_landmark_moves(steps), [])
        self.assertIn("dismount", ex.acts)

    def test_stale_animal_sighting_yields_to_biome_and_stops_when_seen_en_route(self):
        world = BiomeWorld(blocks=_flat_floor(x0=-26, x1=105, z0=-4, z1=4), items={"oak_boat": 1})
        ex, state = world.session()
        memo = memo_for(state)
        with patch("mcagent.skills.world_memo.time.time", return_value=1000):
            memo.record_landmark("goat", (-18, 64, 0), meta={"entity": "goat"})
        memo.record_biome("snowy_slopes", pos=(100, 64, 0))

        def reveal_goat(world, feet):
            if feet[0] >= 20 and not world.entities:
                world.entities.append(_goat(29.5))

        world.on_move = reveal_goat
        with patch("mcagent.skills.world_memo.time.time", return_value=2201):
            steps = drive(BoatWithGoat(radius=32), ex, state)

        moves = _landmark_moves(steps)
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0], 20)
        self.assertIn("dismount", ex.acts)

    def test_at_most_three_empty_anchors_are_visited(self):
        world = BiomeWorld(blocks=_flat_floor(x0=0, x1=75, z0=-4, z1=4), items={"oak_boat": 1})
        ex, state = world.session()
        memo = memo_for(state)
        anchors = [(x, 64, 0) for x in (15, 33, 51, 69)]
        for cell in anchors:
            memo.record_landmark("goat", cell)

        with self.assertRaises(EnvBlocked):
            drive(BoatWithGoat(radius=32), ex, state)

        self.assertEqual([memo.is_blocked(cell, category="landmark", error_code="entity_search_empty")
                          for cell in anchors], [True, True, True, False])
        self.assertNotIn("interact", ex.acts)
