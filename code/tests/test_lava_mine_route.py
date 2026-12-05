"""Bound speculative terrain reads without weakening lava-route movement checks."""
from itertools import product
from math import dist
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import iron_lava, lava_mine_route, nether_mining, ore_ledger
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.world_memo import memo_for
from test_terrain_view import _Clock, _Gateway


class LavaMineRouteTests(unittest.TestCase):
    def session(self, gateway):
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.terrain_view.now = _Clock()
        gateway.motion["on_ground"] = True
        state = State()
        state.set_status(client.status())
        # Harvesting obsidian now stops before any route search without a diamond-tier pick.
        state.set_inventory({"items": [{"name": "diamond_pickaxe", "count": 1, "durability": [15, 100]}],
                             "held": None})
        return CountingExecutor(client, state), state

    def disconnected_cave(self):
        gateway = _Gateway()
        gateway.position = [6.5, -45, 6.5]
        for x, z in product(range(2, 13), repeat=2):
            gateway.blocks[x, -46, z] = gateway.blocks[x, -43, z] = "stone"
        for y, z in product((-45, -44), range(2, 13)):
            gateway.blocks[12, y, z] = "stone"
        # Encased stone behind the cave wall is not a walkable alternative.
        for y, z in product((-45, -44), range(2, 13)):
            gateway.blocks[13, y, z] = "stone"
            gateway.section_names[13, y, z] = "occluded"
        ex, state = self.session(gateway)
        memo = memo_for(state)
        entry, bottom = (16, -44, 6), (15, -45, 6)
        memo.set_mine_shaft(entry, lowest_pos=bottom, route=(entry, bottom))
        for x, z in product(range(17, 22), range(4, 8)):
            pos = (x, -46, z)
            gateway.blocks[pos] = "lava"
            memo.record_seen("lava_source", "lava", pos)
        return gateway, ex, state

    def test_twenty_lava_sources_share_one_nonforced_join_search(self):
        for caller in ("bucket", "obsidian"):
            with self.subTest(caller=caller):
                gateway, ex, state = self.disconnected_cave()
                with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
                      patch.object(lava_mine_route, "_join_path", wraps=lava_mine_route._join_path) as join,
                      patch.object(ore_ledger, "section_mining_blocks",
                                   wraps=ore_ledger.section_mining_blocks) as sections):
                    if caller == "bucket":
                        drive(iron_lava._fill_underground(ex, state), ex)
                    else:
                        with (patch.object(nether_mining, "_obsidian_underground", return_value=True),
                              patch.object(nether_mining, "_mine_nearby_obsidian", return_value=iter(())),
                              patch.object(nether_mining, "_cast_underground_obsidian", return_value=iter(())),
                              self.assertRaises(EnvBlocked)):
                            drive(nether_mining._harvest_obsidian(ex, state, 1, "overworld"), ex)
                self.assertEqual(ex.acts, [])
                self.assertTrue(gateway.sections)
                self.assertLess(gateway.reads.total(), 50)
                self.assertFalse(any(call.kwargs["force"] for call in sections.call_args_list))
                self.assertEqual(join.call_count, 1)

    def test_cached_dry_search_does_not_authorize_a_step_after_floor_changes(self):
        gateway = _Gateway()
        gateway.position = [6.5, -45, 6.5]
        entry, end = (7, -45, 6), (8, -45, 6)
        for x in range(6, 9):
            gateway.blocks[x, -46, 6] = "stone"
        ex, state = self.session(gateway)
        memo_for(state).set_mine_shaft(entry, lowest_pos=end, route=(entry, end))
        search = lava_mine_route._join_path

        def floor_removed_after_search(*args):
            path = search(*args)
            self.assertEqual(path, [entry])
            gateway.blocks[7, -46, 6] = "lava"
            return path

        def visit():
            arrived = yield from lava_mine_route.walk_recorded_lava_route(ex, state, (10, -46, 6))
            self.assertFalse(arrived)

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route, "_join_path", side_effect=floor_removed_after_search)):
            drive(visit(), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.pos, gateway.position)

    def test_resync_rejoins_from_safe_neighbor_after_missing_join_tread(self):
        gateway = _Gateway()
        gateway.position = [6.5, -45, 6.5]
        entry, end = (7, -45, 6), (8, -45, 6)
        for x, z in ((6, 6), (7, 6), (8, 6), (7, 7)):
            gateway.blocks[x, -46, z] = "stone"
        ex, state = self.session(gateway)
        memo_for(state).set_mine_shaft(entry, lowest_pos=end, route=(entry, end))
        starts = []
        next_pos = None

        def call(path, body=None, method="POST", timeout=30):
            if path.lstrip("/") == "control":
                if next_pos is not None:
                    gateway.position = list(next_pos)
                return {"pos": list(gateway.position), "on_ground": True}
            return gateway(path, body, method, timeout)

        def step(ex, state, pos, **_):
            nonlocal next_pos
            starts.append(tuple(state.pos))
            next_pos = pos if len(starts) > 1 else None
            yield {"op": "control", "result": ex.control(forward=True, ms=200)}

        def correction(_):
            gateway.position = [7.5, -45, 7.5]

        def visit():
            self.assertTrue((yield from lava_mine_route.walk_recorded_lava_route(ex, state, (10, -46, 6))))

        ex.client._call = call

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep", side_effect=correction)):
            drive(visit(), ex)
        self.assertEqual(starts, [(6.5, -45, 6.5), (7.5, -45, 7.5), (7.5, -45, 6.5)])
        self.assertEqual(state.pos, [8.5, -45, 6.5])

    def test_sweep_step_off_tread_walks_back_before_replanning(self):
        # ep-001025: gravel pickup pulled the bot one cell off the recorded tread.
        # The route must walk back once instead of discarding the whole descent.
        gateway = _Gateway()
        gateway.position = [5.5, -45, 6.5]
        for x in range(4, 11):
            for z in (5, 6, 7):
                gateway.blocks[x, -46, z] = "stone"
        ex, state = self.session(gateway)
        entry, mid, end = (6, -45, 6), (7, -45, 6), (8, -45, 6)
        memo_for(state).set_mine_shaft(entry, lowest_pos=end, route=(entry, mid, end))
        waypoints, back_steps = [], []

        def sweep(pose):
            waypoints.append(tuple(pose["pos"]))
            if len(waypoints) == 2:
                gateway.position = [7.5, -45, 7.5]
            if False:
                yield {}

        def call(path, body=None, method="POST", timeout=30):
            if path.lstrip("/") == "control":
                return {"pos": list(gateway.position), "on_ground": True}
            return gateway(path, body, method, timeout)

        def step(ex, state, pos, **_):
            back_steps.append((tuple(state.pos), tuple(pos)))
            gateway.position = [pos[0], float(pos[1]), pos[2]]
            yield {"op": "control", "result": ex.control(forward=True, ms=200)}

        ex.client._call = call

        def visit():
            self.assertTrue((yield from lava_mine_route.walk_recorded_lava_route(
                ex, state, (12, -46, 6), on_waypoint=sweep)))

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep")):
            drive(visit(), ex)
        self.assertEqual(state.pos, [8.5, -45, 6.5])
        self.assertIn(((7.5, -45.0, 7.5), (7.5, -45.0, 6.5)), back_steps)

    def test_sweep_landing_on_another_verified_tread_replans_from_it(self):
        gateway = _Gateway()
        gateway.position = [5.5, -45, 6.5]
        for x in range(4, 11):
            for z in (5, 6, 7):
                gateway.blocks[x, -46, z] = "stone"
        ex, state = self.session(gateway)
        entry, mid, end = (6, -45, 6), (7, -45, 6), (8, -45, 6)
        memo_for(state).set_mine_shaft(entry, lowest_pos=end, route=(entry, mid, end))
        waypoints = []

        def sweep(pose):
            waypoints.append(tuple(pose["pos"]))
            if len(waypoints) == 2:
                gateway.position = [6.5, -45, 6.5]
            if False:
                yield {}

        def call(path, body=None, method="POST", timeout=30):
            if path.lstrip("/") == "control":
                return {"pos": list(gateway.position), "on_ground": True}
            return gateway(path, body, method, timeout)

        def step(ex, state, pos, **_):
            gateway.position = [pos[0], float(pos[1]), pos[2]]
            yield {"op": "control", "result": ex.control(forward=True, ms=200)}

        ex.client._call = call

        def visit():
            self.assertTrue((yield from lava_mine_route.walk_recorded_lava_route(
                ex, state, (12, -46, 6), on_waypoint=sweep)))

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route.nav_control, "control_step_to", step),
              patch.object(lava_mine_route, "sleep")):
            drive(visit(), ex)
        self.assertEqual(state.pos, [8.5, -45, 6.5])
        self.assertGreaterEqual(len(waypoints), 3)

    def test_wall_contact_at_player_box_edge_keeps_a_dry_stair_landing(self):
        # ep-000919: the 0.6-wide box centred 0.2 short of a stair riser only
        # touches the riser face; the step itself is a dry stance.
        gateway = _Gateway()
        pos = [7.5, -45.0, 6.7]
        gateway.position = pos
        gateway.blocks[7, -46, 6] = "stone"
        gateway.blocks[7, -44, 7] = "stone"
        ex, state = self.session(gateway)
        self.assertIsNotNone(ore_ledger._dry_edge(ex, tuple(pos), tuple(pos), {}))

    def test_deep_start_surface_departure_miss_is_only_a_route_miss(self):
        # ep-000943: a stair well deep under the surface has no "surface pocket" to
        # leave; a failed departure must not abort the whole bucket goal.
        gateway = _Gateway()
        gateway.position = [6.5, 64, 6.5]
        entry, end = (32, 64, 6), (33, 64, 6)
        gateway.blocks[32, 63, 6] = gateway.blocks[33, 63, 6] = "stone"
        ex, state = self.session(gateway)
        memo_for(state).set_mine_shaft(entry, lowest_pos=end, route=(entry, end))

        def depart(*_args, **_kwargs):
            raise EnvBlocked("当前起脚地形受困，未确认安全的近场出坑路线",
                             missing_predicate="walkable_surface_departure",
                             searched_volume="当前脚格周围八步干地、顶空与承重",
                             wake_on="cell_or_inventory_changed")
            yield  # pragma: no cover

        def visit():
            self.assertFalse((yield from lava_mine_route.walk_recorded_lava_route(ex, state, (32, 64, 8))))

        with (patch.object(lava_mine_route.nav_control, "available", return_value=True),
              patch.object(lava_mine_route, "_join_path", return_value=None),
              patch.object(lava_mine_route, "walk_to_landmark_anchor", depart)):
            drive(visit(), ex)
        self.assertEqual(ex.acts, [])

    def test_guarded_second_press_finishes_a_one_block_descent_from_the_lip(self):
        gateway = _Gateway()
        gateway.position = [6.5, -44, 6.5]
        entry, end = (6, -44, 6), (7, -45, 6)
        for cell in ((6, -45, 6), (7, -46, 6), (8, -46, 6), (8, -45, 6)):
            gateway.blocks[cell] = "stone"
        ex, state = self.session(gateway)
        memo_for(state).set_mine_shaft(entry, lowest_pos=end, route=(entry, end))
        presses = []

        def call(path, body=None, method="POST", timeout=30):
            if path.lstrip("/") == "control":
                if body.get("forward"):
                    presses.append(tuple(gateway.position))
                    gateway.position = [7.1, -44, 6.5] if len(presses) == 1 else [7.5, -45, 6.5]
                return {"pos": list(gateway.position), "on_ground": True}
            return gateway(path, body, method, timeout)

        def visit():
            self.assertTrue((yield from lava_mine_route.walk_recorded_lava_route(ex, state, (7, -47, 7))))

        ex.client._call = call
        with patch.object(lava_mine_route, "sleep"):
            drive(visit(), ex)
        self.assertEqual(presses, [(6.5, -44, 6.5), (7.1, -44, 6.5)])
        self.assertEqual(state.pos, [7.5, -45, 6.5])

    def test_return_to_mine_entrance_requires_both_rays_blocked_unless_melee_is_below(self):
        for case, can_exit in (
            ("rock_wall", True), ("open", False), ("one_ray", False),
            ("wrong_entity", False), ("confirmed_attacker", False), ("lower_melee", True),
        ):
            with self.subTest(case=case):
                gateway = _Gateway()
                start = [6.5, -45, 6.5]
                gateway.position = start.copy()
                entry, bottom = (7, -45, 6), (6, -45, 6)
                gateway.blocks[6, -46, 6] = gateway.blocks[7, -46, 6] = "stone"
                if case in ("rock_wall", "wrong_entity", "confirmed_attacker"):
                    for x, y in product((6, 7), (-45, -44)):
                        gateway.blocks[x, y, 12] = "stone"
                elif case == "one_ray":
                    gateway.blocks[6, -45, 12] = "stone"

                zombie = {"id": 42, "name": "zombie"}
                mob_pos = [6.5, -48, 13.7] if case == "lower_melee" else [6.5, -45, 14.3]
                ex, state = self.session(gateway)
                if case == "confirmed_attacker":
                    state.drain(ex.client)
                memo_for(state).set_mine_shaft(entry, lowest_pos=bottom, route=(entry, bottom))

                def call(path, body=None, method="POST", timeout=30):
                    route = path.lstrip("/")
                    if route == "status":
                        return {**gateway(path, body, method, timeout),
                                "nearest_hostile": {**zombie, "dist": round(dist(gateway.position, mob_pos), 1)}}
                    if route == "get_entities":
                        return {"entities": [{**zombie, "id": 43 if case == "wrong_entity" else 42,
                                              "type": "hostile", "pos": mob_pos}]}
                    if route == "events" and case == "confirmed_attacker":
                        return {"events": [{"seq": 1, "type": "hurt", "source": "mob_attack",
                                            "source_entity": zombie}], "last_seq": 1}
                    if route == "control":
                        if body.get("forward"):
                            gateway.position = [7.5, -45, 6.5]
                        return {"pos": list(gateway.position), "on_ground": True}
                    return gateway(path, body, method, timeout)

                ex.client._call = call
                if case == "confirmed_attacker":
                    state.drain(ex.client)
                    self.assertEqual(state.confirmed_hurt_entity(), zombie)

                def exit_mine():
                    self.assertTrue((yield from lava_mine_route.walk_recorded_lava_route(ex, state, None)))

                if can_exit:
                    drive(exit_mine(), ex)
                    self.assertEqual(state.pos, [7.5, -45, 6.5])
                else:
                    with self.assertRaisesRegex(Replan, "复走矿道未确认安全干燥落脚"):
                        drive(exit_mine(), ex)
                    self.assertEqual(gateway.position, start)
