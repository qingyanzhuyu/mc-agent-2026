"""Dry portal recovery and bucket hauling when the natural shore cannot be used."""
import unittest
from math import dist, floor
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nether_portal
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.landmark_nav import LandmarkRouteBlocked
from mcagent.skills.nether_cast_access import approach_lava_pool
from mcagent.skills.nether_portal_recovery import needs_surface_portal_cast
from mcagent.skills.nether_portal_site import plan_worksite, prepare_worksite
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nether import _arrive, _move
from test_portal_site import _BucketActions, _CampWorld, _apron, _backing, _face, _front


class PortalRecoveryTests(unittest.TestCase):
    def _world(self, *, items, extra, sources):
        world = _CampWorld(self, items={"dirt": 0, "cobblestone": 32, **items},
                           extra={**extra, **dict.fromkeys(sources, "lava")}, observed=tuple(sources))
        world.properties.update(dict.fromkeys(sources, {"level": 0}))
        ex, state = world.session()
        for pos in sources:
            memo_for(state).record_seen("lava_source", "lava", pos)
        return world, ex, state

    def _cast_and_enter(self, world, ex, state, actions, *, scoops):
        overworld = {}

        def ignite(w, **kwargs):
            result = _CampWorld.ignite(w, **kwargs)
            overworld.update(w.blocks)
            return result

        def move(x=None, z=None, *, pos, **kwargs):
            if world.blocks.get(tuple(map(floor, pos))) == "nether_portal":
                return _arrive()(world, pos=pos)
            return _move(world, x=x, z=z, pos=pos, **kwargs)

        world.move_to = move
        world.queue("interact", *([actions] * (30 + scoops)), ignite)
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"},
        ]})
        steps = drive(BuildAndEnterPortal(), ex, state, max_steps=2400)
        self.assertEqual(steps[-1]["op"], "portal_landing")
        self.assertTrue(steps[-1]["advancement_confirmed"])
        world.assert_exhausted()
        return overworld, steps

    def test_levels_first_apron_cell_from_a_dry_neighbor(self):
        start = (0, 64, -1)
        frame = nether_portal.Frame((-1, 64, 1), "x")
        pit = (0, 63, 0)
        raised_head = (0, 65, 0)
        # Other apron columns are also uneven, so none is a live walking goal.
        bumps = {(x, 64, 0): "dirt" for x in (-1, 1, 2)}
        for edit in ("cut", "fill"):
            with self.subTest(edit=edit):
                world, ex, state = self._world(items={"water_bucket": 1, "lava_bucket": 1},
                                               extra={**bumps, (0, 62, 0): "stone"}, sources=())
                if edit == "fill":
                    del world.blocks[pit]
                    target, op = pit, "place"
                else:
                    world.blocks[raised_head] = "dirt"
                    target, op = raised_head, "dig"
                site = plan_worksite(ex, state, start, frame, (0, -1), (), cast=True, open_rear=True)
                self.assertIsNotNone(site)
                self.assertEqual(site.apron[site.first], (0, 64, 0))
                self.assertNotIn(site.apron[site.first], site.route)
                steps = drive(prepare_worksite(ex, state, site), ex, state)
                edit_index = next(i for i, s in enumerate(steps) if s["op"] == op and tuple(s["pos"]) == target)
                step_index = next(i for i, s in enumerate(steps) if s["op"] == "move_to" and s["pos"] == [0, 64, 0])
                self.assertLess(edit_index, step_index)
                self.assertEqual(world.blocks.get(target, "air"), "air" if edit == "cut" else "cobblestone")

    def test_casts_and_enters_open_rear_portal_facing_east_or_south(self):
        for front, frame in (
            ((1, 0), nether_portal.Frame((-4, 64, -2), "z")),
            ((0, 1), nether_portal.Frame((-1, 64, -3), "x")),
        ):
            with self.subTest(front=front):
                world, ex, state = self._world(items={"water_bucket": 1, "lava_bucket": 10}, extra={}, sources=())
                actions = _BucketActions(self, ())
                # Constrain the frame to the plot under test; generation still chooses its orientation.
                with patch("mcagent.skills.nether_portal_site.site_cooling",
                           side_effect=lambda _state, _kind, candidate: candidate != frame):
                    overworld, steps = self._cast_and_enter(world, ex, state, actions, scoops=0)
                self.assertEqual(world.frame, frame)
                last_tread = next(step["pos"] for step in reversed(steps) if "from_cell" in step)
                self.assertIn(tuple(last_tread), _apron(frame, front))
                self.assertTrue(_backing(frame, front).isdisjoint(overworld))
                self.assertEqual(actions.recovered, set(frame.ring))

    def test_partial_portal_requires_surface_return_only_when_all_frames_are_high(self):
        world, ex, state = self._world(items={"obsidian": 11}, extra={}, sources=())
        memo = memo_for(state)
        high = nether_portal.Frame((0, 47, 0), "x")
        memo.record_partial_portal("overworld", high.base, high.axis, high.ring[:3], stand=(0, 47, -1))
        self.assertFalse(needs_surface_portal_cast(state))
        world.st["pos"] = [0.5, 35, 0.5]
        state.refresh_status(ex.client, max_age_s=0)
        remember_underground(state)
        self.assertTrue(needs_surface_portal_cast(state))
        low = nether_portal.Frame((0, 46, 5), "x")
        memo.record_partial_portal("overworld", low.base, low.axis, low.ring[:3], stand=(0, 46, 4))
        self.assertFalse(needs_surface_portal_cast(state))

    def test_partial_portal_spends_carried_obsidian_before_casting_exact_remainder(self):
        frame = nether_portal.Frame((-1, 64, -3), "x")
        placed = frame.ring[:7]
        world, ex, state = self._world(
            items={"diamond_pickaxe": 0, "iron_pickaxe": 1, "obsidian": 1, "water_bucket": 1, "lava_bucket": 2},
            extra=dict.fromkeys(placed, "obsidian"), sources=(),
        )
        actions = _BucketActions(self, ())
        memo = memo_for(state)
        memo.record_partial_portal("overworld", frame.base, frame.axis, placed, stand=(0, 64, -2))
        world.move_to = lambda x=None, z=None, **kw: _move(world, x=x, z=z, **kw)
        world.queue("interact", *([actions] * 6), _CampWorld.ignite)

        drive(BuildAndEnterPortal(build_only=True), ex, state)
        self.assertEqual(world.frame, frame)
        self.assertEqual(len(actions.poured), 2)
        self.assertTrue(actions.poured.isdisjoint(placed))
        self.assertEqual(world.items["obsidian"], 0)
        self.assertEqual(memo.partial_portals(dimension="overworld"), ())
        world.assert_exhausted()

    def test_blocked_descent_reports_missing_lava_and_cools_route(self):
        source = (20, 11, -1)
        midway = (17, 54, -1)
        tunnel = {(x, y, z): "stone" for x in range(12, 23) for y in range(53, 59)
                  for z in range(-5, 4) if z != -1 or y not in (54, 55)}
        world, ex, state = self._world(items={"water_bucket": 1, "bucket": 1}, extra=tunnel, sources=())
        memo_for(state).record_seen("lava_source", "lava", source)

        def descend(executor, current, target, **_):
            self.assertEqual(target, source)
            yield {"op": "move_to", "result": executor.move_to(pos=[17.5, 54, -0.5], rng=0)}
            current.refresh_status(executor.client, max_age_s=0)
            return False

        with (patch("mcagent.skills.nether_cast_access.walk_recorded_lava_route", side_effect=descend) as route,
              patch.object(memo_for(state), "get_camp", return_value=None)):
            with self.assertRaisesRegex(EnvBlocked, "地下.*mine_obsidian") as caught:
                drive(BuildAndEnterPortal(build_only=True), ex, state)
            self.assertEqual(caught.exception.missing_predicate, "portal_lava_sources")
            self.assertEqual(caught.exception.wake_on, "cooldown")
            self.assertIn("需 10 块黑曜石", BuildAndEnterPortal.blocked(state))
            with self.assertRaises(LandmarkRouteBlocked):
                drive(approach_lava_pool(ex, state, midway), ex, state)
            route.assert_called_once()
        self.assertEqual(tuple(map(floor, state.pos)), midway)
        self.assertEqual(ex.acts, ["move_to"])

    def test_first_attempt_excavates_levels_casts_and_enters_near_pool(self):
        sources = {(x, 63, 6) for x in range(-10, 13, 2)}
        stone = {(x, y, 0): "stone" for x in range(-4, 5) for y in range(64, 69)}
        gap = (0, 63, 1)
        # Keep excavation available without enabling the durable-pick shortcut to an alternate site.
        world, ex, state = self._world(
            items={"diamond_pickaxe": 0, "stone_pickaxe": 1, "lava_bucket": 1, "water_bucket": 1},
            extra={**stone, (0, 62, 1): "stone"}, sources=sorted(sources),
        )
        del world.blocks[gap]
        memo = memo_for(state)
        actions = _BucketActions(self, sources)

        # No camp: the first attempt must use the observed pool without requiring a back wall.
        with patch.object(memo, "get_camp", return_value=None):
            overworld, _ = self._cast_and_enter(world, ex, state, actions, scoops=9)

        frame = world.frame
        face = _face(frame)
        self.assertTrue(face <= stone.keys())
        self.assertTrue(face <= {tuple(call["pos"]) for op, call in world.calls if op == "dig"})
        self.assertTrue(any(max(dist(frame.at(u, 0), pos) for u in (1, 2)) <= 8 for pos in sources))
        self.assertEqual(actions.poured, set(frame.ring))
        self.assertEqual(actions.recovered, set(frame.ring))
        self.assertEqual(overworld.get(gap), "cobblestone")
        self.assertTrue(_backing(frame, (0, -1)).isdisjoint(overworld))
        for direction in ((0, -1), (0, 1)):
            for x, y, z in _apron(frame, direction):
                self.assertIn(overworld.get((x, y - 1, z)), {"stone", "cobblestone"})
        self.assertEqual(memo.active_portals(dimension="the_nether"), ((80, 50, -31),))

    def test_high_pool_arrival_builds_on_the_lower_dry_terrace(self):
        start = (0, 64, -1)
        bank = (16, 68, 0)
        # The main pool is four blocks below the landing. A dry set of steps to
        # the west reaches its rim; the east side has a broad lower terrace.
        sources = {(9, 64, z) for z in range(-8, 8)}
        terrace = {(x, 66, z): "stone" for x in range(12, 24) for z in range(-10, 10)}
        rim = {(10, 64, z): "stone" for z in range(-9, 9)}
        ledge = {(11, 65, z): "stone" for z in range(-9, 9)}
        obstruction = {(12, 67, -2): "oak_log", (12, 67, -1): "leaf_litter"}
        cuts = {(x, 67, 2): "clay" for x in range(13, 23)}
        world, ex, state = self._world(items={"water_bucket": 1, "bucket": 1},
                                      extra={**terrace, **rim, **ledge, **obstruction, **cuts,
                                             (16, 67, 0): "stone"}, sources=sources)
        world.blocks = {cell: name for cell, name in world.blocks.items()
                        if cell in sources or cell[1] != 63 or cell == (0, 63, -1)}

        # Isolate the gateway's arrival receipt from landmark navigation. The
        # natural caster, terrain planner, bucket actions and entry all run.
        def arrive_at_bank(executor, current, departure):
            self.assertEqual(departure, start)
            pos = [bank[0] + 0.5, bank[1], bank[2] + 0.5]
            yield {"op": "move_to", "result": executor.move_to(pos=pos, rng=0)}
            current.refresh_status(executor.client, max_age_s=0)
            return bank

        actions = _BucketActions(self, sources)

        with patch("mcagent.skills.nether_portal_recovery.approach_lava_pool", side_effect=arrive_at_bank):
            overworld, steps = self._cast_and_enter(world, ex, state, actions, scoops=10)

        frame = world.frame
        self.assertEqual(frame.base[1], bank[1] - 1)
        self.assertTrue(any(s.get("from_cell") == list(bank) and s["pos"][1] == bank[1] - 1 for s in steps))
        self.assertTrue(any(max(dist(frame.at(u, 0), pos) for u in (1, 2)) <= 8 for pos in sources))
        dug = {tuple(call["pos"]) for op, call in world.calls if op == "dig"}
        self.assertTrue(cuts.keys() & _face(frame) & dug)
        self.assertEqual(overworld[12, 67, -2], "oak_log")
        front = (0, -1) if frame.axis == "x" else (-1, 0)
        self.assertTrue(_backing(frame, front).isdisjoint(overworld))
        self.assertEqual(actions.poured, set(frame.ring))
        self.assertEqual(actions.recovered, set(frame.ring))

    def test_unstable_shore_start_casts_at_camp_after_crafting_buckets_for_multi_load(self):
        self._cast_at_camp_with_bucket_load(empty=0, expected=2)

    def test_existing_two_bucket_set_crafts_two_more_and_hauls_three_lava_at_once(self):
        self._cast_at_camp_with_bucket_load(empty=1, expected=3)

    def _cast_at_camp_with_bucket_load(self, *, empty, expected):
        sources = {(x, 63, -12) for x in range(-11, 12, 2)}
        near_source = (1, 63, -3)
        world, ex, state = self._world(items={"water_bucket": 1, "bucket": empty, "iron_ingot": 6}, extra={
            (0, 63, -1): "stone_slab", (1, 64, -2): "crafting_table",
        }, sources={near_source, *sources})
        world.observed += ((1, 64, -2),)

        def craft(w, *, item, count, **_):
            self.assertEqual((item, count), ("bucket", 1))
            self.assertGreaterEqual(w.items["iron_ingot"], 3)
            self.assertNotEqual(tuple(map(floor, w.st["pos"])), (0, 64, -1))
            w.items["iron_ingot"] -= 3
            w.items["bucket"] = w.items.get("bucket", 0) + 1
            return {"crafted": item, "gained": 1}

        actions = _BucketActions(self, {near_source, *sources})
        loads = []

        def use_bucket(w, *, pos, item, **kwargs):
            if item == "lava_bucket":
                loads.append(w.items[item])
            return actions(w, pos=pos, item=item, **kwargs)

        world.queue("craft", craft, craft)
        world.queue("interact", *([use_bucket] * 40), _CampWorld.ignite)
        steps = drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=2400)

        self.assertEqual(steps[0]["from_cell"], [0, 64, -1])
        self.assertLess(ex.acts.index("craft"), ex.acts.index("interact"))
        self.assertLessEqual(dist(world.frame.base, (0, 64, 0)), 6)
        self.assertGreater(min(dist(world.frame.base, pos) for pos in sources), 8)
        self.assertTrue(_backing(world.frame, _front(world, world.frame)).isdisjoint(world.blocks))
        self.assertEqual(actions.recovered, set(world.frame.ring))
        self.assertEqual(len(actions.fetched), 10)
        self.assertEqual(max(loads), expected)
        interactions = [tuple(call["pos"]) for op, call in world.calls if op == "interact"]
        self.assertTrue(any(a in sources and b in sources for a, b in zip(interactions, interactions[1:])))
        self.assertEqual(state.count("bucket"), expected)
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_third_failure_rotates_away_from_the_same_worksite(self):
        sources = {(x, 63, -12) for x in range(-8, 10, 2)}
        world, ex, state = self._world(items={"lava_bucket": 1, "water_bucket": 1}, extra={}, sources=sources)
        prepare_worksite = nether_portal.prepare_worksite
        attempted = []

        def prepare(executor, current, site):
            attempted.append(site.frame)
            if site.frame == attempted[0]:
                raise Replan("fixture cannot use this worksite")
            return prepare_worksite(executor, current, site)

        with patch.object(nether_portal, "prepare_worksite", side_effect=prepare):
            for _ in range(3):
                with self.assertRaisesRegex(Replan, "站位不稳.*fixture cannot use this worksite"):
                    drive(BuildAndEnterPortal(build_only=True), ex, state)
            self.assertEqual(attempted, [attempted[0]] * 3)
            self.assertTrue({"dig", "place", "interact"}.isdisjoint(ex.acts))
            actions = _BucketActions(self, sources)
            world.queue("interact", *([actions] * 39), _CampWorld.ignite)
            drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=2400)

        self.assertEqual(attempted[3:], [world.frame])
        self.assertNotEqual(world.frame, attempted[0])
        self.assertEqual(actions.recovered, set(world.frame.ring))
        world.assert_exhausted()
