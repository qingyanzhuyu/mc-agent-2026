"""C-1322: prepare a dry portal site when the natural shore cannot be used."""
import unittest
from math import dist, floor
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import nether_portal
from mcagent.skills.nether import BuildAndEnterPortal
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

    def test_two_selection_misses_then_excavates_levels_casts_and_enters_near_pool(self):
        sources = {(x, 63, 6) for x in range(-10, 13, 2)}
        stone = {(x, y, 0): "stone" for x in range(-4, 5) for y in range(64, 69)}
        gap = (0, 63, 1)
        world, ex, state = self._world(items={"lava_bucket": 1, "water_bucket": 1},
                                      extra={**stone, (0, 62, 1): "stone"}, sources=sources)
        del world.blocks[gap]
        memo = memo_for(state)
        miss = EnvBlocked("未确认干燥净空且可进入的铸门位置", missing_predicate="safe_portal_site",
                          searched_volume="fixture", wake_on="chunk_moved")

        def miss_natural_site(executor, current, start, **mode):
            if mode.get("ruins_only") or mode.get("pool_only"):
                return nether_portal._cast_portal_frame_from_lava(executor, current, start, **mode)
            raise miss

        # No camp: the third attempt must build a source-backed site, not a camp portal.
        with patch.object(memo, "get_camp", return_value=None):
            with patch("mcagent.skills.nether_portal_recovery._cast_portal_frame_from_lava",
                       side_effect=miss_natural_site) as select:
                for _ in range(2):
                    with self.assertRaisesRegex(EnvBlocked, "没找到平地") as blocked:
                        drive(BuildAndEnterPortal(build_only=True), ex, state)
                    self.assertEqual(blocked.exception.missing_predicate, "safe_portal_site")
                self.assertEqual(sum(not (call.kwargs.get("ruins_only") or call.kwargs.get("pool_only"))
                                     for call in select.call_args_list), 2)
            self.assertTrue({"dig", "place", "interact"}.isdisjoint(ex.acts))
            actions = _BucketActions(self, sources)
            world.queue("advancements", {"advancements": [
                {"id": "minecraft:story/enter_the_nether", "status": "completed"},
            ]})

            def move(x=None, z=None, *, pos, **kwargs):
                if world.blocks.get(tuple(map(floor, pos))) == "nether_portal":
                    return _arrive()(world, pos=pos)
                return _move(world, x=x, z=z, pos=pos, **kwargs)

            world.move_to = move
            overworld = {}

            def ignite(w, **kwargs):
                result = _CampWorld.ignite(w, **kwargs)
                overworld.update(w.blocks)
                return result

            world.queue("interact", *([actions] * 39), ignite)
            steps = drive(BuildAndEnterPortal(), ex, state, max_steps=2400)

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
        self.assertEqual(steps[-1]["op"], "portal_landing")
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(memo.active_portals(dimension="the_nether"), ((80, 50, -31),))
        world.assert_exhausted()

    def test_unstable_shore_start_casts_at_camp_after_crafting_buckets_for_multi_load(self):
        sources = {(x, 63, -12) for x in range(-11, 12, 2)}
        near_source = (1, 63, -3)
        world, ex, state = self._world(items={"water_bucket": 1, "iron_ingot": 6}, extra={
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
        self.assertIn(2, loads)
        interactions = [tuple(call["pos"]) for op, call in world.calls if op == "interact"]
        self.assertTrue(any(a in sources and b in sources for a, b in zip(interactions, interactions[1:])))
        self.assertEqual(state.count("bucket"), 2)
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
