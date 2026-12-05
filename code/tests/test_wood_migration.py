"""Offline contracts for C-435 wood radar, coastal crossings, and dry rollback."""
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.policy import RulePlanner, _extract_escape_intent
from mcagent.loop.starter_skills import GatherWood, ScoutIsland, reset_world_memo
from mcagent.loop.wood_migration import (
    Waterline, can_swim, scout_coast, water_entry_locked, wood_water_route_cooling, wooded_radar,
)
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import escape, nav_control
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_terrain_view import _Clock, _Gateway


_ORIGIN = (1.5, 64.0, 0.5)
_BANK = (8.5, 64.0, 0.5)
_DIM = "overworld"


def _arrive(pos, *, wet=False, submerged=False, grounded=True, **status):
    def reply(world, **_):
        world.st.update(pos=list(pos), in_water=wet, submerged=submerged, on_ground=grounded, **status)
        return {"pos": list(pos)}
    return reply


class _Coast(ScriptedWorld):
    def __init__(self, *, shore=8, rise=0, log=None):
        blocks = {(x, y, z): "stone" for x in range(-2, 2) for y in (62, 63) for z in range(-1, 2)}
        blocks.update({(x, y, z): "water" for x in range(2, 40) for y in (61, 62) for z in range(-2, 3)})
        if shore is not None:
            blocks.update({(x, y, z): "grass_block" for x in range(shore, shore + 5)
                           for y in range(62, 64 + rise) for z in range(-2, 3)})
        if log is not None:
            blocks[log] = "oak_log"
        super().__init__(pos=_ORIGIN, blocks=blocks, items={"stone_axe": 1})
        self.st.update(dimension=_DIM, oxygen=20, is_day=True, in_water=False, submerged=False)
        self.wood_scan_radii = []
        self.edge_reads = 0

    def status(self, timeout=10):
        if self.edge_reads:
            self.edge_reads -= 1
            if not self.edge_reads:
                _arrive((2.375, 61.1, 0.5), wet=True, submerged=True, grounded=False)(self)
        return super().status(timeout)

    def find_blocks(self, types=None, radius=16, limit=64, **_):
        if types and "oak_log" in types:
            self.wood_scan_radii.append(radius)
        rows = sorted((math.dist(cell, self.st["pos"]), cell, name) for cell, name in self.blocks.items()
                      if types is None or name in types)
        return {"blocks": [{"name": name, "pos": list(cell)} for dist, cell, name in rows if dist <= radius][:limit]}

    def dig(self, *args, **kwargs):
        if self.st["in_water"] or self.st["submerged"] or not self.st["on_ground"]:
            raise AssertionError("wood must be cut from verified dry ground")
        return super().dig(*args, **kwargs)

    def queue_landing(self):
        self.queue("control",
                   _arrive((2.375, 62.7, 0.5), wet=True, grounded=False),
                   _arrive((4.625, 62.7, 0.5), wet=True, grounded=False),
                   _arrive((6.875, 62.7, 0.5), wet=True, grounded=False),
                   _arrive(_BANK))


class WoodMigrationTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def _run(self, ex, fn, *args, **kwargs):
        result = None

        def crossing():
            nonlocal result
            result = yield from fn(ex, ex.state, *args, **kwargs)

        steps = drive(crossing(), ex)
        return result, steps

    def _control_crossing(self, ex, target=_BANK):
        return self._run(ex, nav_control.control_coastal_swim, target, 62, segments=1,
                         permitted=lambda st, **phase: can_swim(ex.state, st, **phase))

    def _scout_coast(self, ex, banks):
        state = ex.state
        return self._run(ex, scout_coast, Waterline(ex, state, _DIM), state.pos, banks, lambda _: False)

    def _assert_rollback(self, world):
        ex, state = world.session()
        landed, steps = self._control_crossing(ex)
        self.assertFalse(landed, "a dry return is not a successful crossing")
        self.assertEqual(state.pos, list(_ORIGIN))
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        self.assertEqual([step["reason"] for step in steps], ["coastal_swim", "coastal_return", "coastal_return"])
        self.assertLess(math.sin(steps[0]["yaw"]), -0.9)
        self.assertTrue(steps[1]["jump"])
        self.assertFalse(steps[1]["forward"], "submerged rollback must lift before pressing forward")
        self.assertTrue(steps[2]["forward"])
        self.assertGreater(math.sin(steps[2]["yaw"]), 0.9)
        world.assert_exhausted()
        return steps

    def test_permission_lost_at_dry_edge_reobserves_water_then_rolls_back(self):
        world = _Coast()

        def leave_bank(world, **_):
            world.edge_reads = 2  # First status is airborne and falsely dry; next is submerged.
            return _arrive((2.375, 63.8, 0.5), grounded=False, oxygen=10)(world)

        world.queue("control", leave_bank, _arrive((2.375, 62.7, 0.5), wet=True, grounded=False), _arrive(_ORIGIN))
        steps = self._assert_rollback(world)
        self.assertNotIn("error_code", steps[0])

    def test_entry_timeout_rolls_back_from_observed_submersion_without_replay(self):
        world = _Coast()

        def leave_bank(world, **_):
            _arrive((2.375, 61.1, 0.5), wet=True, submerged=True, grounded=False)(world)
            raise ApiError("timeout", "control timed out after leaving the bank")

        world.queue("control", leave_bank, _arrive((2.375, 62.7, 0.5), wet=True, grounded=False), _arrive(_ORIGIN))
        steps = self._assert_rollback(world)
        self.assertEqual(steps[0]["error_code"], "timeout")
        self.assertIn(("stop", {}), world.calls)

    def test_new_gap_after_launch_is_reobserved_and_rolls_back(self):
        world = _Coast()

        def open_gap(world, **_):
            for z in range(-2, 3):
                world.blocks.pop((6, 62, z))
            return _arrive((4.0, 62.7, 0.5), wet=True, grounded=False)(world)

        world.queue("control", open_gap, _arrive(_ORIGIN))
        ex, state = world.session()

        landed, steps = self._control_crossing(ex)

        self.assertFalse(landed)
        self.assertEqual([step["reason"] for step in steps], ["coastal_swim", "coastal_return"])
        self.assertGreater(math.sin(steps[-1]["yaw"]), 0.9)
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        world.assert_exhausted()

    def test_section_scan_does_not_treat_an_unknown_cell_over_void_as_water(self):
        gateway = _Gateway()
        gateway.position = list(_ORIGIN)
        gateway.motion.update(on_ground=True, in_water=False, submerged=False, is_day=True, oxygen=20)
        gateway.blocks.update({(x, y, 0): "stone" for x in (1, 8) for y in (62, 63)})
        gateway.blocks.update({(x, 62, 0): "water" for x in (2, 4, 5, 6, 7)})
        gateway.section_names[3, 62, 0] = "unknown"
        client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.terrain_view = type(client.terrain_view)(client, clock=_Clock())
        state = State()
        state.set_status(client.status())
        ex = CountingExecutor(client, state)

        self.assertEqual(self._control_crossing(ex), (False, []))
        self.assertTrue(gateway.sections)
        self.assertFalse(ex.acts)
        self.assertIn((3, 62, 0), gateway.reads)

    def test_scout_rejects_observed_high_and_far_banks_without_launching(self):
        for shore, rise in ((8, 2), (30, 0)):
            with self.subTest(shore=shore, rise=rise):
                world = _Coast(shore=shore, rise=rise)
                ex, state = world.session()
                landed, steps = self._scout_coast(ex, ((shore + 0.5, 64.0 + rise, 0.5),))
                self.assertFalse(landed)
                self.assertEqual(steps, [])
                self.assertFalse(ex.acts)
                self.assertEqual(state.pos, list(_ORIGIN))

    def test_coastal_control_does_not_launch_toward_a_two_block_shelf_over_water(self):
        world = _Coast()
        for x in range(8, 13):
            world.blocks[x, 62, 0] = "water"  # The lip at y=63 has no solid base at the waterline.
        ex, _ = world.session()

        self.assertEqual(self._control_crossing(ex), (False, []))
        self.assertFalse(ex.acts)

    def test_scout_never_treats_a_forest_bearing_as_an_offshore_landing(self):
        world = _Coast(shore=None)
        world.blocks = {cell: name for cell, name in world.blocks.items()
                        if name == "water" or (cell[0], cell[2]) == (1, 0)}
        ex, state = world.session()
        memo_for(state).record_landmark("forest", (96, 64, 0), meta={"radar": True})

        with self.assertRaises(Replan):
            drive(ScoutIsland(radius=24), ex, state)

        self.assertFalse(set(ex.acts) & {"move_to", "control"})
        self.assertEqual(state.pos, list(_ORIGIN))

    def test_scout_uses_one_segment_to_reach_an_observed_low_bank_toward_wood(self):
        world = _Coast()
        world.queue_landing()
        ex, state = world.session()
        memo_for(state).record_landmark("forest", (96, 64, 0), meta={"radar": True})
        with patch.object(nav_control, "control_coastal_swim", wraps=nav_control.control_coastal_swim) as swim:
            steps = drive(ScoutIsland(radius=24), ex, state)
        self.assertEqual(swim.call_count, 1)
        self.assertEqual(swim.call_args.kwargs["segments"], 1)
        self.assertTrue(any(step and step.get("reason") == "coastal_swim" for step in steps))
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.pos, list(_BANK))
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        world.assert_exhausted()

    def test_wet_scout_tries_nearest_dry_shore_before_exploring(self):
        world = _Coast()
        _arrive((2.5, 62.7, 0.5), wet=True, grounded=False)(world)
        world.queue("move_to", _arrive(_ORIGIN))
        ex, state = world.session()
        memo_for(state).record_landmark("forest", (96, 64, 0), meta={"radar": True})

        with (patch.object(world, "find_blocks", wraps=world.find_blocks) as scan,
              patch("mcagent.loop.starter_skills.scout_coast", side_effect=AssertionError("wet scout tried crossing"))):
            steps = drive(ScoutIsland(radius=24), ex, state)

        self.assertEqual(scan.call_args_list[0].kwargs["radius"], 8, "shore search must precede exploration scans")
        self.assertEqual([step["reason"] for step in steps], ["dry_shore"])
        self.assertEqual(state.pos, list(_ORIGIN))
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        world.assert_exhausted()

    def test_scout_that_drifts_into_water_before_launch_hands_off_to_shore_search(self):
        world = _Coast()
        memo_target = (96, 64, 0)
        ex, state = world.session()
        memo_for(state).record_landmark("forest", memo_target, meta={"radar": True})
        scan = world.find_blocks

        def scan_water_then_drift(*args, **kwargs):
            found = scan(*args, **kwargs)
            if kwargs.get("types") == ["water"]:
                _arrive((2.5, 62.7, 0.5), wet=True, grounded=False)(world)
            return found

        world.queue("move_to", _arrive(_ORIGIN))
        with (patch.object(world, "find_blocks", side_effect=scan_water_then_drift),
              patch("mcagent.loop.starter_skills.scout_coast", side_effect=AssertionError("wet scout tried crossing"))):
            steps = drive(ScoutIsland(radius=24), ex, state)

        self.assertEqual([step["reason"] for step in steps], ["dry_shore"])
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        world.assert_exhausted()

    def test_failed_crossing_cools_same_direction_after_dry_or_wet_rollback(self):
        for still_wet in (False, True):
            with self.subTest(still_wet=still_wet):
                world = _Coast()
                world.queue("control",
                            _arrive((2.375, 62.7, 0.5), wet=True, grounded=False, oxygen=10),
                            _arrive((2.1, 62.7, 0.5), wet=True, grounded=False, oxygen=7)
                            if still_wet else _arrive(_ORIGIN))
                ex, state = world.session()

                landed, steps = self._scout_coast(ex, (_BANK,))

                self.assertIs(landed, False)
                self.assertEqual([step["reason"] for step in steps], ["coastal_swim", "coastal_return"])
                self.assertIs(state.st["in_water"], still_wet)
                # Model a later successful rescue. Its arrival does not erase the launch failure.
                _arrive(_ORIGIN, oxygen=20)(world)
                state.set_status(world.status())
                self.assertEqual(self._scout_coast(ex, (_BANK,)), (None, []))
                # Across an 8-block target bucket, but the same heading and shoreline.
                self.assertEqual(self._scout_coast(ex, ((8.5, 64.0, -0.5),)), (None, []))
                _arrive((0.5, 64.0, 0.5))(world)
                state.set_status(world.status())
                self.assertEqual(self._scout_coast(ex, (_BANK,)), (None, []))
                world.assert_exhausted()

    def test_gather_crosses_to_a_low_bank_before_cutting(self):
        world = _Coast(log=(10, 64, 0))
        world.queue_landing()
        ex, state = world.session()

        steps = drive(GatherWood(count=1), ex, state)

        self.assertEqual(state.count("oak_log"), 1)
        self.assertTrue(any(step and step.get("reason") == "coastal_swim" for step in steps))
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        self.assertNotIn("move_to", ex.acts)
        world.assert_exhausted()

    def test_night_escape_locks_reentry_only_after_dry_landing_for_120_seconds(self):
        now = 100.0
        with patch("mcagent.runtime.time.monotonic", side_effect=lambda: now):
            world = _Coast()
            _arrive((2.375, 62.7, 0.5), wet=True, grounded=False, is_day=False)(world)
            ex, state = world.session()
            self.assertEqual(_extract_escape_intent(state), ("surface", "in_water_night"))
            self.assertTrue(water_entry_locked(state))
            self.assertFalse(state.night_water_reentry_locked())

            now = 110.0
            _arrive((1.7, 63.8, 0.5), grounded=False, is_day=True)(world)
            state.set_status(world.status())
            self.assertFalse(state.night_water_reentry_locked())

            now = 130.0
            _arrive(_ORIGIN)(world)
            state.set_status(world.status())
            now = 249.999
            self.assertTrue(water_entry_locked(state))
            self.assertFalse(self._scout_coast(ex, (_BANK,))[0])
            self.assertFalse(ex.acts)

            now = 250.0
            self.assertFalse(water_entry_locked(state))
            world.queue_landing()
            self.assertTrue(self._scout_coast(ex, (_BANK,))[0])
            world.assert_exhausted()

    def test_night_gather_blocks_crossing_and_cools_only_the_launch_stance(self):
        target = (10, 64, 0)
        world = _Coast(log=target)
        world.st["is_day"] = False
        ex, state = world.session()
        wood = GatherWood(count=1)

        with self.assertRaises(EnvBlocked) as blocked:
            drive(wood, ex, state)

        error = blocked.exception
        self.assertEqual(error.missing_predicate, "wood_across_water")
        self.assertFalse(set(ex.acts) & {"move_to", "control", "dig"})
        cache = voxel_cache_for(state)
        self.assertTrue(wood_water_route_cooling(cache, _DIM, (1.8, 64.0, 0.5), target))
        self.assertTrue(wood_water_route_cooling(cache, _DIM, _ORIGIN, (11, 68, 0)))
        self.assertFalse(wood_water_route_cooling(cache, _DIM, (0.5, 64.0, 0.5), target))
        self.assertFalse(wood_water_route_cooling(cache, "the_nether", _ORIGIN, target))
        self.assertFalse(wood_water_route_cooling(cache, _DIM, _ORIGIN, (16, 64, 0)))

        planner = RulePlanner(ledger=())
        planner.record_environment_block(wood, error, state)
        state.set_status({**state.st, "pos": [1.8, 64.0, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIs(planner.environment_block(wood.attempted_scope), error)
        state.set_status({**state.st, "pos": [0.5, 64.0, 0.5]})
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(wood.attempted_scope))

    def test_wet_night_approach_hands_off_to_shore_escape_on_both_move_receipts(self):
        target, wet_site, dry_site = (7, 64, 0), (3.5, 62.7, 1.5), (3.5, 64.0, 0.5)
        for error_code in (None, "path_not_found"):
            with self.subTest(error_code=error_code):
                world = _Coast(shore=7, log=target)
                world.st["is_day"] = False
                world.blocks.update({(x, y, 0): "stone" for x in range(2, 7) for y in (62, 63)})
                ex, state = world.session()
                starts = []

                def approach(world, **_):
                    receipt = _arrive(wet_site, wet=True, grounded=False)(world)
                    if error_code:
                        raise ApiError(error_code, "approach entered water")
                    return receipt

                def rescue(ex, state):
                    starts.append(state.snapshot())
                    yield {"op": "control", "result": ex.control(jump=True, ms=350)}
                    return True

                world.queue("move_to", approach)
                world.queue("control", _arrive(dry_site))
                with patch.object(escape, "escape_water_to_shore", rescue):
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(GatherWood(count=1, night_start=True), ex, state)

                self.assertEqual(blocked.exception.missing_predicate, "wood_across_water")
                self.assertEqual(ex.acts, ["move_to", "control"])
                self.assertEqual(len(starts), 1)
                self.assertIs(starts[0]["in_water"], True)
                self.assertEqual(starts[0]["pos"], list(wet_site))
                self.assertEqual(state.pos, list(dry_site))
                self.assertTrue(nav_control.on_dry_ground(ex, state.st))
                self.assertTrue(state.night_water_reentry_locked())
                cache = voxel_cache_for(state)
                self.assertTrue(wood_water_route_cooling(cache, _DIM, _ORIGIN, target))
                self.assertFalse(wood_water_route_cooling(cache, _DIM, dry_site, target))
                world.assert_exhausted()

    def test_empty_64_scan_records_128_wood_radar_and_prioritizes_scout(self):
        distant_log = (-96, 82, 0)
        world = _Coast()
        world.blocks = {(0, 79, 0): "terracotta", distant_log: "oak_log"}
        world.st.update(pos=[0.5, 80.0, 0.5], biome="badlands")
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("village", (35, 80, 0), meta={"radar": True})
        with self.assertRaises(EnvBlocked) as blocked:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(blocked.exception.missing_predicate, "exposed_log")
        self.assertEqual(world.wood_scan_radii[-2:], [64, 128])
        self.assertFalse(set(ex.acts) & {"move_to", "control", "dig"})
        radar = wooded_radar(memo, state.pos, _DIM)
        self.assertIsNotNone(radar)
        self.assertEqual((radar.kind, radar.pos, radar.direction), ("forest", distant_log, (-1.0, 0.0)))

        planner = RulePlanner(ledger=(), registry={cls.name: cls for cls in (GatherWood, ScoutIsland, SurveyIsland)})
        scout = planner._choose_explore_fallback(
            state, scout_radius=24, survey_reason="survey", scout_reason="scout",
        ).skill
        self.assertIsInstance(scout, ScoutIsland)


class BarrenMigrationTests(unittest.TestCase):
    _ORIGIN_CELL = (1, 64, 0)
    _LOG = (149, 64, 3)

    class _World(_Coast):
        """Dry, section-backed corridor with independently observed wood."""

        def __init__(self, log=None):
            super().__init__()
            self.blocks = {(x, 63, z): "stone" for x in range(-32, 192) for z in range(-20, 21)}
            if log is not None:
                self.blocks[log] = "oak_log"
            self.items.clear()
            self.st.update(time_of_day=3000, nearest_hostile={})
            self.scans = []
            self.hostiles = []
            self.on_move = None

        def find_blocks(self, types=None, radius=16, limit=64, **kwargs):
            result = super().find_blocks(types=types, radius=radius, limit=limit, **kwargs)
            self.scans.append((tuple(types or ()), radius, [tuple(row["pos"]) for row in result["blocks"]]))
            return result

        def get_entities(self, radius=32, types=None):
            return {"entities": [mob for mob in self.hostiles if (not types or mob["name"] in types)
                                 and math.dist(mob["pos"], self.st["pos"]) <= radius]}

        def move_to(self, x=None, z=None, y=None, *, pos=None, stop_on=None, **_):
            target = tuple(pos) if pos is not None else (x, self.st["pos"][1] if y is None else y, z)
            request = {"start": tuple(self.st["pos"]), "target": target, "stop_on": stop_on}
            self.calls.append(("move_to", request))
            if self.on_move is not None:
                return self.on_move(self, **request)
            return _arrive(target)(self)

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    @staticmethod
    def _record(planner, state, predicate, *, crossing=ScoutIsland, local_sources_missing=True):
        from mcagent.loop.starter_skills import _no_wood_blocked
        from mcagent.loop.wood_migration import wood_across_water_blocked
        from mcagent.skills.survival_food import FoodSourceBlocked, GatherFood

        if predicate == "exposed_log":
            skill, error = GatherWood(), _no_wood_blocked()
        elif predicate == "wood_across_water":
            skill, error = crossing(), wood_across_water_blocked()
        else:
            assert predicate == "food_source"
            skill, error = GatherFood(), FoodSourceBlocked(
                "附近未找到可获取的食源", seen_prey=set(), empty_scan=True,
                local_sources_missing=local_sources_missing,
            )
        planner.record_environment_block(skill, error, state)

    @staticmethod
    def _observe(world, state, **status):
        world.st.update(status)
        state.set_status(world.status())

    def _confirm(self, planner, state):
        for predicate in ("exposed_log", "food_source", "wood_across_water"):
            self._record(planner, state, predicate)
        memo = memo_for(state)
        self.assertEqual(memo.barren_migration_origin(state.pos), self._ORIGIN_CELL)
        return memo

    def _session(self, world, *, startup=False):
        gateway = _Gateway()
        gateway.blocks = world.blocks
        gateway.motion = world.st
        client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=15),
                        log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.move_to = world.move_to
        client.find_blocks = world.find_blocks
        client.get_entities = world.get_entities
        state = State()
        state.set_status(client.status())
        state.set_inventory(client.inventory())
        if startup:
            memo_for(state).set_spawn(_ORIGIN)
        return CountingExecutor(client, state), state, RulePlanner(station_client=client)

    def _restore(self, world, source):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "world_memo.json"
            source.save_checkpoint(path)
            ex, state, planner = self._session(world)
            self.assertTrue(memo_for(state).load_checkpoint(path))
        return ex, state, planner

    def _dispatch(self, planner, state):
        from mcagent.skills.barren_migration import RelocateBarrenArea

        decision = planner.choose(state)
        self.assertIsInstance(decision.skill, RelocateBarrenArea, decision.reason)
        self.assertEqual(decision.skill.name, "relocate_barren_area")
        self.assertEqual(decision.skill.args, {})
        self.assertTrue(decision.environment_recovery)
        return decision.skill

    @staticmethod
    def _grove(world, x, *, trunks=4):
        world.blocks.update({(x + i * 3, y, 4): "oak_log"
                             for i in range(trunks) for y in range(64, 69)})

    def _sparse_spawn(self):
        world = self._World()
        self._grove(world, -8, trunks=2)
        self._grove(world, 84)
        return world

    def test_sparse_opening_moves_toward_dense_wood_and_establishes_camp_once(self):
        world = self._sparse_spawn()
        ex, state, planner = self._session(world)
        memo = memo_for(state)
        memo.set_spawn(_ORIGIN)

        drive(self._dispatch(planner, state), ex, state)

        moves = [call for name, call in world.calls if name == "move_to"]
        self.assertGreater(len(moves), 1)
        self.assertGreater(moves[0]["target"][0], moves[0]["start"][0])
        self.assertTrue(any(r == 128 and (84, 64, 4) in hits for _, r, hits in world.scans))
        live_logs = [cell for cell, name in world.blocks.items()
                     if name == "oak_log" and math.dist(cell, state.pos) <= 32]
        self.assertGreaterEqual(len(live_logs), 20)
        self.assertEqual(memo.get_camp()["pos"], list(map(math.floor, state.pos)))
        self.assertEqual(memo.get_spawn(), list(self._ORIGIN_CELL))
        self.assertIsNone(memo.barren_migration_origin(state.pos))  # No C-1149 evidence was fabricated.

        # With the original spawn sparse again, a fresh planner at spawn must not relocate a second time.
        _arrive(_ORIGIN)(world)
        _, restored, fresh_planner = self._restore(world, memo)
        world.wood_scan_radii.clear()
        self.assertNotEqual(getattr(fresh_planner.choose(restored).skill, "name", None), "relocate_barren_area")
        self.assertEqual(world.wood_scan_radii, [])

    def test_twenty_local_logs_keep_the_opening_unchanged(self):
        world = self._sparse_spawn()
        self._grove(world, -8)
        _, state, planner = self._session(world, startup=True)
        choice = planner.choose(state)
        self.assertNotEqual(getattr(choice.skill, "name", None), "relocate_barren_area")
        self.assertEqual(world.wood_scan_radii, [32])
        self.assertIsNone(memo_for(state).get_camp())
        for cell in list(world.blocks):
            if cell[0] < 10 and world.blocks[cell] == "oak_log":
                del world.blocks[cell]
        planner.choose(state)
        self.assertEqual(world.wood_scan_radii, [32])

    def test_startup_migration_never_departs_at_night_injured_or_sealed(self):
        for danger in ({"is_day": False, "time_of_day": 16000}, {"health": 9, "food": 17}, {}):
            with self.subTest(danger=danger):
                world = self._sparse_spawn()
                ex, state, planner = self._session(world, startup=True)
                skill = self._dispatch(planner, state)
                self._observe(world, state, **danger)
                if not danger:
                    state.set_sealed_shelter({"pos": list(_ORIGIN), "dim": _DIM, "kind": "bury"})
                self.assertNotEqual(getattr(planner.choose(state).skill, "name", None), skill.name)
                with self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, [])

    def test_startup_radar_ignores_forest_behind_void_and_distant_memo_wood(self):
        for void in (True, False):
            with self.subTest(void=void):
                world = self._sparse_spawn() if void else self._World()
                ex, state, planner = self._session(world, startup=True)
                memo = memo_for(state)
                if void:
                    memo.record_void_edge((45, 4))
                else:
                    self._grove(world, 245)
                    memo.record_landmark("forest", (245, 64, 4), meta={"radar": True})
                decision = planner.choose(state)
                self.assertNotEqual(getattr(decision.skill, "name", None), "relocate_barren_area")
                self.assertEqual(world.wood_scan_radii, [32, 128])
                self.assertEqual(ex.acts, [])

    def test_three_distinct_failures_confirm_within_96_horizontal_blocks(self):
        for crossing in (GatherWood, ScoutIsland):
            with self.subTest(crossing=crossing.name):
                world = _Coast()
                _, state = world.session()
                planner = RulePlanner(ledger=())
                memo = memo_for(state)
                self._record(planner, state, "exposed_log")
                self._observe(world, state, pos=[32.5, 150.0, 0.5])
                self._record(planner, state, "wood_across_water", crossing=crossing)
                self.assertIsNone(memo.barren_migration_origin(state.pos))
                self._observe(world, state, pos=[97.5, 64.0, 0.5])
                self._record(planner, state, "food_source")
                self.assertEqual(memo.barren_migration_origin(state.pos), self._ORIGIN_CELL)

    def test_duplicates_and_nonlocal_food_failure_do_not_confirm(self):
        world = _Coast()
        _, state = world.session()
        planner = RulePlanner(ledger=())
        self._record(planner, state, "exposed_log")
        self._record(planner, state, "exposed_log")
        self._record(planner, state, "wood_across_water", crossing=GatherWood)
        self._record(planner, state, "wood_across_water", crossing=ScoutIsland)
        self._record(planner, state, "food_source", local_sources_missing=False)
        self.assertIsNone(memo_for(state).barren_migration_origin(state.pos))
        self._record(planner, state, "food_source")
        self.assertEqual(memo_for(state).barren_migration_origin(state.pos), self._ORIGIN_CELL)

    def test_far_and_different_dimension_failures_do_not_confirm(self):
        for pos, dimension in (([76.5, 64.0, 75.5], _DIM), (list(_ORIGIN), "the_nether")):
            with self.subTest(pos=pos, dimension=dimension):
                world = _Coast()
                _, state = world.session()
                planner = RulePlanner(ledger=())
                self._record(planner, state, "exposed_log")
                self._record(planner, state, "food_source")
                self._observe(world, state, pos=pos, dimension=dimension)
                self._record(planner, state, "wood_across_water")
                self.assertIsNone(memo_for(state).barren_migration_origin(state.pos))
                self._observe(world, state, pos=list(_ORIGIN), dimension=_DIM)
                self.assertIsNone(memo_for(state).barren_migration_origin(state.pos))
                self._record(planner, state, "wood_across_water")
                self.assertEqual(memo_for(state).barren_migration_origin(state.pos), self._ORIGIN_CELL)

    def test_checkpoint_restores_confirmed_area_before_first_dispatch(self):
        world = self._World()
        _, state, planner = self._session(world)
        memo = self._confirm(planner, state)

        _, restored, fresh_planner = self._restore(world, memo)
        self.assertEqual(memo_for(restored).barren_migration_origin(restored.pos), self._ORIGIN_CELL)
        self._dispatch(fresh_planner, restored)

    def test_planner_prioritizes_migration_even_at_eight_health_on_dry_ground(self):
        for hp in (20, 8):
            with self.subTest(hp=hp):
                world = self._World(log=self._LOG)
                world.st.update(health=hp, food=17)
                ex, state, planner = self._session(world)
                ordinary = planner.choose(state)
                self.assertNotEqual(getattr(ordinary.skill, "name", None), "relocate_barren_area")
                memo = self._confirm(planner, state)
                memo.record_seen("wood", "oak_log", self._LOG)

                migration = self._dispatch(planner, state)
                self.addCleanup(migration.abort)
                self.assertFalse(migration.step(ex, state))
                move, = [call for name, call in world.calls if name == "move_to"]
                self.assertGreater(move["target"][0], move["start"][0])
                self.assertFalse(world.st["in_water"])

    def test_night_low_oxygen_and_hostile_preempt_migration(self):
        enemy = {"name": "zombie", "pos": [4.5, 64.0, 0.5], "dist": 3.0}
        for danger in ({"is_day": False, "time_of_day": 16000}, {"oxygen": 5, "in_water": True, "on_ground": False},
                       {"nearest_hostile": enemy}):
            with self.subTest(danger=danger):
                world = self._World(log=self._LOG)
                ex, state, planner = self._session(world)
                memo = self._confirm(planner, state)
                memo.record_seen("wood", "oak_log", self._LOG)
                migration = self._dispatch(planner, state)
                world.st.update(danger)
                if "nearest_hostile" in danger:
                    world.hostiles = [enemy]
                state.set_status(ex.client.status())
                choice = planner.choose(state)
                self.assertNotEqual(getattr(choice.skill, "name", None), migration.name)
                # A dispatch chosen one observation earlier must not move either.
                with self.assertRaises(Replan):
                    drive(migration, ex, state)
                self.assertFalse(set(ex.acts) & {"move_to", "control"})
                self.assertEqual(memo.barren_migration_origin(state.pos), self._ORIGIN_CELL)

    def test_relocation_replaces_old_camp_only_with_fresh_logs_and_dry_support(self):
        world = self._World(log=self._LOG)
        ex, state, planner = self._session(world)
        memo = self._confirm(planner, state)
        old_bed = (2, 64, 0)
        memo.set_camp(_ORIGIN, bed=old_bed)
        memo.record_seen("wood", "oak_log", self._LOG)
        _arrive((88.5, 64.0, 0.5))(world)
        state.set_status(ex.client.status())

        drive(self._dispatch(planner, state), ex, state)
        moves = [call for name, call in world.calls if name == "move_to"]
        self.assertGreaterEqual(len(moves), 2)
        for call in moves:
            x, _, z = call["start"]
            tx, _, tz = call["target"]
            distance = math.hypot(tx - x, tz - z)
            self.assertGreaterEqual(distance, 6)
            self.assertLessEqual(distance, 24)
            self.assertTrue({"hurt", "death"}.issubset(call["stop_on"]))
        self.assertTrue(any("oak_log" in types and radius <= 32 and self._LOG in hits
                            for types, radius, hits in world.scans))
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        self.assertEqual(memo.get_camp()["pos"], list(map(math.floor, state.pos)))
        self.assertIn(old_bed, memo.stations("bed"))
        self.assertIsNone(memo.barren_migration_origin(state.pos))
        self.assertEqual(memo.barren_migration_origin(_ORIGIN), self._ORIGIN_CELL)

    def test_remembered_wood_or_unsupported_arrival_cannot_replace_camp(self):
        log = (111, 64, 3)
        for fresh_log in (False, True):
            with self.subTest(fresh_log=fresh_log):
                world = self._World(log=log if fresh_log else None)
                ex, state, planner = self._session(world)
                memo = self._confirm(planner, state)
                memo.set_camp(_ORIGIN)
                memo.record_seen("wood", "oak_log", log)
                _arrive((92.5, 64.0, 0.5))(world)
                state.set_status(ex.client.status())

                def approach(world, *, target, **_):
                    if len([name for name, _ in world.calls if name == "move_to"]) > 1:
                        raise ApiError("interrupted", "halted after the first landing", {"cause": "hurt"})
                    if fresh_log:
                        x, y, z = map(math.floor, target)
                        floor = (x, y - 1, z)
                        world.blocks.pop(floor)
                        ex.client.invalidate_block_cache(pos=floor)
                    return _arrive(target)(world)

                world.on_move = approach
                with self.assertRaises(Replan):
                    drive(self._dispatch(planner, state), ex, state)
                self.assertLess(math.dist(state.pos, log), 12)
                self.assertIs(nav_control.on_dry_ground(ex, state.st), not fresh_log)
                self.assertEqual(memo.get_camp()["pos"], list(self._ORIGIN_CELL))
                self.assertEqual(memo.barren_migration_origin(state.pos), self._ORIGIN_CELL)

    def test_checkpoint_after_death_resumes_beyond_original_area(self):
        world = self._World(log=self._LOG)
        ex, state, planner = self._session(world)
        memo = self._confirm(planner, state)
        memo.set_camp(_ORIGIN)
        memo.record_seen("wood", "oak_log", self._LOG)
        _arrive((92.5, 64.0, 0.5))(world)
        state.set_status(ex.client.status())

        def die_on_move(world, *, target, **_):
            _arrive(target, alive=False, health=0)(world)
            raise ApiError("interrupted", "died on the way to the new shore", {"cause": "death"})

        world.on_move = die_on_move
        with self.assertRaises(Replan):
            drive(self._dispatch(planner, state), ex, state)
        state.set_status(ex.client.status())
        self.assertEqual(state.death_epoch, 1)
        self.assertGreater(state.pos[0] - _ORIGIN[0], 96)
        self.assertEqual(memo.barren_migration_origin(state.pos), self._ORIGIN_CELL)
        self.assertEqual(memo.get_camp()["pos"], list(self._ORIGIN_CELL))
        self.assertEqual(ex.acts, ["move_to"])
        world.on_move = None

        world.st.update(alive=True, health=20)
        resumed_ex, resumed_state, resumed_planner = self._restore(world, memo)
        resumed = memo_for(resumed_state)
        self.assertEqual(resumed.barren_migration_origin(resumed_state.pos), self._ORIGIN_CELL)
        drive(self._dispatch(resumed_planner, resumed_state), resumed_ex, resumed_state)
        self.assertTrue(nav_control.on_dry_ground(resumed_ex, resumed_state.st))
        self.assertEqual(resumed.get_camp()["pos"], list(map(math.floor, resumed_state.pos)))
        self.assertIsNone(resumed.barren_migration_origin(resumed_state.pos))

    def test_migration_paths_to_dry_landing_past_a_two_step_rise(self):
        world = self._World()
        world.st["pos"] = [1.5, 68.0, 0.5]
        world.blocks = {(1, 67, 0): "stone", (2, 68, 0): "stone",
                        **{(x, 69, 0): "stone" for x in range(3, 48)}, (27, 70, 0): "oak_log"}
        ex, state, planner = self._session(world)
        for predicate in ("exposed_log", "food_source", "wood_across_water"):
            self._record(planner, state, predicate)
        memo = memo_for(state)

        drive(self._dispatch(planner, state), ex, state)

        first = next(call for name, call in world.calls if name == "move_to")
        self.assertGreater(first["target"][0], 3)
        self.assertEqual(first["target"][1], 70)
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))
        self.assertEqual(memo.get_camp()["pos"], list(map(math.floor, state.pos)))

    def test_migration_bridges_a_one_block_water_gap_before_crossing(self):
        world = self._World()
        gap = (2, 67, 0)
        world.blocks = {(1, 67, 0): "stone", gap: "water",
                        **{(x, 67, 0): "stone" for x in range(3, 48)}, (27, 68, 0): "oak_log"}
        world.st["pos"] = [1.5, 68.0, 0.5]
        ex, state, planner = self._session(world)
        state.set_inventory({"items": [{"name": "cobblestone", "count": 1, "slot": 0}]})
        for predicate in ("exposed_log", "food_source", "wood_across_water"):
            self._record(planner, state, predicate)

        steps = drive(self._dispatch(planner, state), ex, state)

        self.assertEqual([step["op"] for step in steps[:2]], ["place", "move_to"])
        self.assertEqual(world.blocks[gap], "cobblestone")
        self.assertGreater(state.pos[0], 3)
        self.assertTrue(nav_control.on_dry_ground(ex, state.st))

    def test_crosses_to_known_shore_over_200_blocks_away_and_pauses_at_night(self):
        from mcagent.skills.barren_migration import RelocateBarrenArea
        from tests.test_ocean_departure import Ocean

        log = (245, 65, 0)
        world = Ocean(((log, "oak_log"),), origin=(1, 0), sand_height=lambda x, z: 63 if x >= 230 else 0)
        ex, state = world.session()
        memo = self._confirm(RulePlanner(ledger=()), state)
        memo.record_seen("wood", "oak_log", log)
        migration = RelocateBarrenArea()
        self.assertFalse(migration.step(ex, state))
        self.assertTrue(world.st["in_water"])
        self.assertLess(world.st["pos"][0], 128)

        world.st["time_of_day"] = 16000
        with self.assertRaisesRegex(Replan, "入夜"):
            migration.step(ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertIsNone(memo.get_camp())

        world.st["time_of_day"] = 3000
        drive(RelocateBarrenArea(), ex, state)
        self.assertGreaterEqual(state.pos[0], 230)
        self.assertFalse(state.st["in_water"])
        self.assertEqual(memo.get_camp()["pos"], list(map(math.floor, state.pos)))
