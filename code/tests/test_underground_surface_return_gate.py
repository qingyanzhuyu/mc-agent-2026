"""Offline regressions for underground dispatch and verified mine-exit treads."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop, RulePlanner
from mcagent.loop import brake_ledger
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import MINE_RETURN_WAKE, PlanDecision
from mcagent.loop.starter_skills import GatherWood, ScoutIsland
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import base, diamond_site, mine_exit_steps, mine_exit_supply, mine_return, surface_return
from mcagent.skills.surface_return import ReturnToSurface
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.t4_quick_exploits import DecoratedPotSherds
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.voxel_cache import get_cached_blocks
from mcagent.skills.world_memo import memo_for
from tests.test_cooldown_state_machine import _FakeClock, _patch_clock
from tests.test_loop_soak import RichGridWorld
from tests.test_terrain_view import _Clock, _Gateway

START = (0.5, 59, 0.5)
EAST = (1.5, 60, 0.5)
ENTRY = (3.5, 64, 0.5)
FLOOR = {(0, 58, 0): "stone", (0, 64, 0): "stone"}


class ExitWorld(RichGridWorld):
    pick_left = 129

    def __init__(self, blocks, items=None, *, route=(), start=START):
        super().__init__(pos=start, blocks=blocks, items=items)
        self.st.update(dimension="overworld", is_day=True, on_ground=True)
        self.edges = set(zip(route, route[1:]))
        self.moves = []
        self.cuts = []
        self.placed = []

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        target = tuple(pos) if pos is not None else (x, y, z)
        self.moves.append(target)
        if (tuple(self.st["pos"]), target) not in self.edges:
            raise ApiError("path_not_found", "no traversable hop")
        self.st["pos"] = list(target)
        return {"pos": list(target)}

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for entry in inv["items"]:
            if entry["name"] == "stone_pickaxe":
                entry["durability"] = [self.pick_left, 131]
        return inv

    def dig(self, pos, collect=True, *, stop_on=None):
        self.cuts.append(tuple(pos))
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def place(self, item, pos=None, *, stop_on=None):
        self.placed.append((item, tuple(pos)))
        return super().place(item, pos, stop_on=stop_on)


PIT_BOTTOM = (0.5, 56, 0.5)
PIT_TOP = (0.5, 69, 0.5)
PIT_EXIT = (1.5, 69, 0.5)


class PillarExitWorld(ExitWorld):
    """Script takeoff and landing observations around the real Executor/place contract."""

    def __init__(self, *, stock=20, overhead=None, covered=False):
        blocks = {(0, 55, 0): "stone"}
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            blocks.update({(dx, y, dz): "stone" for y in range(56, 69)})
        blocks[1, 68, 0] = "grass_block"
        if covered:
            blocks[0, 73, 0] = "stone"
        if overhead:
            blocks[0, 62, 0] = overhead
        super().__init__(blocks, {"cobblestone": stock}, start=PIT_BOTTOM, route=(PIT_TOP, PIT_EXIT))
        self.rest_y = PIT_BOTTOM[1]

    def posture(self, sneak=None, shield=None, *, jump=None):
        result = super().posture(sneak, shield, jump=jump)
        if jump:
            self.rest_y = round(self.st["pos"][1])
        if jump is not None:
            self.st.update(on_ground=not jump)
            self.st["pos"][1] = self.rest_y + (1.2 if jump else 0)
        return result

    def place(self, item, pos=None, *, stop_on=None):
        result = super().place(item, pos, stop_on=stop_on)
        if self.st["jumping"] and tuple(pos) == (0, self.rest_y, 0):
            self.rest_y += 1
            self.st["pos"][1] = self.rest_y + 1.2
        return result


class CutPillarWorld(PillarExitWorld):
    bottom = (0.5, 40, 0.5)
    rim = (1.5, 64, 0.5)

    def __init__(self, *, stock=40, pick_left=30):
        super().__init__(stock=stock)
        self.blocks = {(0, 39, 0): "stone"}
        self.blocks.update({(0, y, 0): "stone" for y in range(42, 64)})
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            self.blocks.update({(x, y, z): "stone" for y in range(40, 64)})
        self.st["pos"] = list(self.bottom)
        self.rest_y = 40
        self.edges = {((0.5, 64, 0.5), self.rim)}
        self.items["stone_pickaxe"] = 1
        self.pick_left = pick_left

    def dig(self, pos, collect=True, *, stop_on=None):
        if self.st.get("jumping"):
            raise AssertionError("must dig from a grounded stance")
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "stone":
            self.pick_left -= 1
            if not self.pick_left:
                del self.items["stone_pickaxe"]
        return result

    def place(self, item, pos=None, *, stop_on=None):
        if self.st.get("jumping"):
            x, y, z = pos
            if any(self.blocks.get((x, y + dy, z), "air") != "air" for dy in (1, 2, 3)):
                raise AssertionError("full jump needs clearance through y+3")
        return super().place(item, pos, stop_on=stop_on)


class _ExitTerrainGateway(_Gateway):
    """Section wire fixture with a held pick and a scripted pair of stair landings."""

    def __init__(self):
        super().__init__()
        self.position = [5.5, 55, 5.5]
        self.motion["on_ground"] = True
        self.cuts = []

    def __call__(self, path, body=None, method="POST", timeout=30):
        if path == "inventory":
            pick = {"name": "stone_pickaxe", "count": 1, "durability": [129, 131]}
            return {"items": [pick], "held": pick}
        if path == "move_to":
            self.position = [body["x"], body["y"], body["z"]]
            return {"pos": self.position}
        if path == "dig":
            self.cuts.append(self._cell(body))
        return super().__call__(path, body, method, timeout)


class TerrainTreadTest(unittest.TestCase):
    def setUp(self):
        self.gateway = _ExitTerrainGateway()
        self.client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                                    block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(self.client.session.close)
        self.client._call = self.gateway
        self.client.terrain_view = type(self.client.terrain_view)(self.client, clock=_Clock())
        self.client._route_support["control"] = False
        self.ex = CountingExecutor(self.client, state := State())
        state.set_status(self.client.status())
        state.set_inventory(self.client.inventory())
        self.guard = surface_return._Guard(self.ex, state)

    def test_eight_column_bypass_reuses_section_snapshot_for_stair_and_wall_checks(self):
        self.gateway.position = [0.5, 58, 0.5]
        self.ex.state.set_status(self.client.status())
        self.gateway.blocks.update({(x, y, 0): "stone" for x in range(1, 9) for y in (57, 58, 59, 60)})
        self.gateway.blocks.update({(x, 61, 0): "sand" for x in range(8)})
        self.gateway.blocks[9, 58, 0] = "stone"

        search = mine_exit_steps.StepSearch(self.ex, set(), set(), {}, set(), 0)
        route = search.bypass_for_stairs((0, 58, 0), (("stone_pickaxe", 129),), set())

        self.assertEqual([hop.dest for hop in route], [(x, 58, 0) for x in range(1, 9)] + [(9, 59, 0)])
        self.assertFalse(self.gateway.reads)
        self.assertTrue(self.gateway.sections)
        self.assertEqual(max(self.gateway.sections.values()), 1)

    def test_stair_excavation_uses_sections_without_point_probes(self):
        start, middle, end = (5, 55, 5), (6, 56, 5), (7, 57, 5)
        materials = {(6, 56, 5): "stone", (6, 57, 5): "deepslate",
                     (7, 57, 5): "granite", (7, 58, 5): "dirt"}
        self.gateway.blocks.update({(5, 54, 5): "stone", (6, 55, 5): "stone", (7, 56, 5): "stone", **materials})
        stock = (("stone_pickaxe", 129),)

        def plan(origin):
            return mine_exit_steps.StepSearch(self.ex, set(), set(), {}, set(), 0).new_stairs(origin, stock)

        def climb():
            for origin, dest in ((start, middle), (middle, end)):
                steps = plan(origin)
                self.assertEqual([step.dest for step in steps], [dest])
                self.assertEqual((yield from mine_exit_steps.execute_step(
                    self.guard, origin, steps[0], set())), (dest, None))

        # A second decision at the same stance must not refetch the warm section.
        plan(start)
        self.assertEqual(self.gateway.sections, {(0, 3, 0): 1})
        plan(start)
        self.assertEqual(self.gateway.sections, {(0, 3, 0): 1})
        drive(climb(), self.ex)

        self.assertEqual(self.gateway.cuts, list(materials))
        self.assertEqual(tuple(self.gateway.position), (7.5, 57, 5.5))
        self.assertFalse(self.gateway.reads)

    def test_unknown_blocks_and_explicit_rechecks_use_live_point_evidence(self):
        cell = (6, 56, 5)
        for rock, recheck in (("obsidian", False), ("unrecognized_block", False), ("stone", True)):
            with self.subTest(rock=rock, recheck=recheck):
                self.gateway.blocks[cell] = rock
                # Reject authoritative evidence even when a previous check or a type suggests success.
                with patch.object(self.gateway, "block_at", return_value={
                    "name": rock, "diggable": True, "harvest_tool_ok": False,
                }):
                    before = self.gateway.reads[cell]
                    self.assertFalse(mine_exit_steps.harvestable(self.ex, cell, {"name": rock}, recheck=recheck))
                    self.assertEqual(self.gateway.reads[cell], before + 1)

    def test_late_dig_confirmation_invalidates_the_section_read_before_the_update(self):
        origin, cut = (5, 55, 5), (6, 56, 5)
        self.gateway.blocks.update({(5, 54, 5): "stone", (6, 55, 5): "stone", cut: "stone"})
        step = mine_exit_steps.Step(cut, cuts=(cut,), hard=("stone",))
        attempts = []

        def gateway(path, body, method, timeout):
            if path == "dig":
                attempts.append(self.gateway._cell(body))
                raise ApiError("dig_unconfirmed", "server confirmation timed out")
            if path == "get_block" and self.gateway._cell(body) == cut:
                # Recovery gets the update after the section was sampled.
                self.gateway.blocks[cut] = "air"
            return self.gateway(path, body, method, timeout)

        def climb():
            self.assertEqual((yield from mine_exit_steps.execute_step(
                self.guard, origin, step, set())), (cut, None))

        with patch.object(self.client, "_call", side_effect=gateway):
            drive(climb(), self.ex)

        self.assertEqual(attempts, [cut])
        self.assertEqual(self.gateway.reads, {cut: 1})

    def test_pillar_skylines_reuse_section_reads_for_higher_landings(self):
        origin = (15, 56, 0)
        first, second = (16, 59, 0), (16, 63, 0)
        roof = (15, 73, 0)
        self.gateway.position = [15.5, 56, 0.5]
        self.gateway.blocks.update(
            {(15, 55, 0): "stone", roof: "stone", (16, 58, 0): "stone", (16, 62, 0): "stone",
             (16, 83, 0): "stone"},
        )
        # Opaque geometry over both side landings, in a section not used for their footing.
        self.gateway.section_names[(16, 83, 0)] = "occluded"
        state = self.ex.state
        state.refresh_status(self.client, max_age_s=0)
        state.set_inventory({"items": [{"name": "cobblestone", "count": 20, "slot": 0}]})

        self.assertEqual(surface_return._sky_obstruction(self.ex, origin), roof)
        self.assertEqual(
            surface_return._pillar_exit(self.ex, state, state.st, origin, roof, known=(first, second)), first,
        )
        # The higher landing's near roof shares the section already read for its stance.
        self.assertEqual(self.gateway.sections[(1, 4, 0)], 1)
        self.assertEqual(self.gateway.sections[(1, 5, 0)], 1)
        self.assertFalse(self.gateway.reads)

    def test_skyline_checks_waterlogging_before_ignoring_leaves(self):
        leaf, roof = (0, 74, 0), (0, 76, 0)
        self.gateway.blocks[roof] = "stone"
        self.gateway.section_names[leaf] = "oak_leaves"
        wet = {"name": "oak_leaves", "properties": {"waterlogged": True}}
        dry = {"name": "oak_leaves", "properties": {"waterlogged": False}}
        with patch.object(self.gateway, "block_at", side_effect=(dry, wet)):
            self.assertEqual(surface_return._sky_obstruction(self.ex, (0, 72, 0)), roof)
            self.assertEqual(surface_return._sky_obstruction(self.ex, (0, 72, 0)), leaf)
        self.assertEqual(self.gateway.reads, {leaf: 2})

    def test_open_sky_finishes_with_two_section_tokens_and_no_point_reads(self):
        state = self.ex.state
        self.gateway.position = [5.5, 64, 5.5]
        self.gateway.blocks[(5, 63, 5)] = "stone"
        state.set_status(self.client.status())
        surface_return.remember_underground(state)

        view = self.client.terrain_view
        clock = view.now
        # Previous landing and lower-column evidence is still fresh, but its
        # request tokens have already returned.
        view.prefetch([(5, y, 5) for y in (63, 64, 96, 112)])
        clock.advance(1.125)
        view.prefetch([(16 * i, 64, 16) for i in range(-6, 7)])
        clock.advance(0.875)

        with patch.object(surface_return.time, "sleep", side_effect=clock.advance) as sleep:
            records = drive(ReturnToSurface(), self.ex, state)

        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (5, 64, 5))
        waited = sum(c.args[0] for c in sleep.call_args_list)
        self.assertGreater(waited, 0)
        self.assertLessEqual(waited, 0.25)
        self.assertEqual({cy: n for (cx, cy, cz), n in self.gateway.sections.items() if cx == cz == 0},
                         {cy: 2 if cy == 4 else 1 for cy in range(3, 20)})
        self.assertFalse(self.gateway.reads)

    def test_open_sky_reads_all_sixteen_sections_with_eleven_tokens_left(self):
        view = self.client.terrain_view
        clock = view.now
        # Spend five tokens off-column; only the oldest expires before the scan.
        view.prefetch([(0, 64, 16)])
        clock.advance(0.5)
        view.prefetch([(16 * i, 64, 16) for i in range(1, 5)])
        clock.advance(0.5)
        started_at = clock()

        with patch.object(surface_return.time, "sleep", side_effect=clock.advance):
            self.assertIsNone(surface_return._sky_obstruction(self.ex, (5, 64, 5)))

        self.assertLessEqual(clock() - started_at, 1.1)
        self.assertEqual({cy: n for (cx, cy, cz), n in self.gateway.sections.items() if cx == cz == 0},
                         dict.fromkeys(range(4, 20), 1))
        self.assertFalse(self.gateway.reads)

    def _return_during_section_token_race(self, spent_tokens):
        state = self.ex.state
        self.gateway.position = [5.5, 62, 5.5]
        self.gateway.blocks[(5, 61, 5)] = "stone"
        state.set_status(self.client.status())
        surface_return.remember_underground(state)

        view = self.client.terrain_view
        clock = view.now
        # Prime the stance and one far section without consuming scan-time tokens.
        view.prefetch([(5, y, 5) for y in (61, 62, 304)])
        clock.advance(1.0)
        view.prefetch([(16 * i, 64, 16) for i in range(-7, -7 + spent_tokens)])
        started_at = clock()

        def competing_scan(delay):
            clock.advance(delay)
            if clock() - started_at == 1.0:
                # A competing observer wins the first wakeup and takes the returned tokens.
                view.prefetch([(16 * i, 64, 32) for i in range(-7, 8)])

        with patch.object(surface_return.time, "sleep", side_effect=competing_scan):
            records = drive(ReturnToSurface(), self.ex, state)

        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (5, 62, 5))
        self.assertLessEqual(clock() - started_at, 2.1)
        self.assertFalse(self.gateway.reads)

    def test_return_survives_token_expiry_at_first_sky_section(self):
        self._return_during_section_token_race(spent_tokens=15)  # First sky section starts at Y=64.

    def test_return_survives_token_expiry_partway_up_open_sky(self):
        self._return_during_section_token_race(spent_tokens=5)

    def test_missing_near_sky_section_recovers_the_roof_with_one_batch(self):
        roof = (5, 70, 5)
        self.gateway.blocks[roof] = "stone"
        self.gateway.section_errors[(0, 4, 0)] = ApiError("not_loaded", "section unavailable")
        with patch.object(self.client, "get_blocks_batch", wraps=self.client.get_blocks_batch) as batch:
            self.assertEqual(surface_return._sky_obstruction(self.ex, (5, 64, 5)), roof)

        batch.assert_called_once()
        self.assertEqual(self.gateway.sections, {(0, 4, 0): 1})
        self.assertEqual(self.gateway.reads, {(5, y, 5): 1 for y in range(66, 80)})

    def test_missing_near_sections_do_not_fan_out_past_one_forced_batch(self):
        for cy in (4, 5):
            self.gateway.section_errors[(0, cy, 0)] = ApiError("not_loaded", "section unavailable")

        with self.assertRaisesRegex(Replan, "天空列观测未完成"):
            surface_return._sky_obstruction(self.ex, (5, 64, 5))

        self.assertEqual(self.gateway.sections, {(0, 4, 0): 1, (0, 5, 0): 1})
        self.assertEqual(self.gateway.reads, {(5, y, 5): 1 for y in range(66, 80)})

    def test_unloaded_high_section_does_not_wait_even_when_it_uses_the_last_token(self):
        view = self.client.terrain_view
        clock = view.now
        view.prefetch([(16 * i, 64, 16) for i in range(-6, 6)])
        clock.advance(0.875)
        self.gateway.section_errors[(0, 14, 0)] = ApiError("not_loaded", "chunk not loaded")

        with patch.object(surface_return.time, "sleep", side_effect=clock.advance) as sleep:
            with self.assertRaisesRegex(Replan, "天空列观测未完成"):
                surface_return._sky_obstruction(self.ex, (5, 190, 5))

        sleep.assert_not_called()
        self.assertEqual(self.gateway.sections[(0, 14, 0)], 1)
        self.assertFalse(self.gateway.reads)

    def test_unloaded_high_section_accepts_recent_but_not_old_point_evidence(self):
        roof = (5, 224, 5)
        self.gateway.blocks[roof] = "stone"
        self.gateway.section_errors[(0, 14, 0)] = ApiError("not_loaded", "chunk not loaded")
        clock = self.client.terrain_view.now
        with patch.object(surface_return.time, "monotonic", clock):
            self.client.get_block(roof, use_sections=False)
            self.assertEqual(surface_return._sky_obstruction(self.ex, (5, 190, 5)), roof)

            clock.advance(1.0)
            with self.assertRaisesRegex(Replan, "天空列观测未完成"):
                surface_return._sky_obstruction(self.ex, (5, 190, 5))

        self.assertEqual(self.gateway.reads, {roof: 1})

    def test_high_sky_probe_does_not_wait_past_its_budget_or_guess_open_sky(self):
        view = self.client.terrain_view
        clock = view.now
        view.prefetch([(16 * i, 64, 16) for i in range(-6, 7)])
        started_at = clock()

        def competing_scan(delay):
            self.assertLessEqual(clock() + delay - started_at, 1.1)
            clock.advance(delay)
            # Another reader takes the returned tokens before the sky scan resumes.
            view.prefetch([(16 * i, 64, 32) for i in range(-7, 8)])

        with patch.object(surface_return.time, "sleep", side_effect=competing_scan):
            with self.assertRaisesRegex(surface_return._MissingVoxels, "天空列观测未完成"):
                surface_return._sky_obstruction(self.ex, (5, 190, 5))

        self.assertGreater(clock() - started_at, 0)
        self.assertLessEqual(clock() - started_at, 1.1)
        self.assertFalse(self.gateway.reads)


class SurfaceReturnTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))
        self.clock = self.enterContext(patch.object(surface_return, "monotonic", return_value=100.0))

    def session(self, world, trail=()):
        ex, state = world.session()
        memo_for(state).set_mine_shaft(ENTRY, lowest_pos=START)
        mine_return.record_mine_trail(state, trail or (ENTRY, START), scope=state.world_scope())
        return ex, state

    def test_surface_goals_return_from_a_mine_before_dispatch(self):
        for name in ("brush_archaeology", "overworld_expedition", "catch_aquatic_mob"):
            with self.subTest(skill=name):
                # The expedition already rejects Y<58, so use a higher mine stance.
                y = 59 if name == "overworld_expedition" else 40
                world = ExitWorld({(0, y - 1, 0): "stone"}, {
                    "iron_pickaxe": 1, "brush": 1, "water_bucket": 1, "bread": 8,
                }, start=(0.5, y, 0.5))
                _, state = world.session()
                goal = GoalSpec(name, name, "T2", 15, name, stage="graduated")
                surface_return.remember_underground(state)
                self.assertTrue(surface_return.is_underground(state))

                decision = RulePlanner(ledger=(goal,), target_goal=goal.id).choose_for_objective(state)
                self.assertIsInstance(decision.skill, ReturnToSurface, decision.reason)
                self.assertIn(name, decision.reason)

                world.st["pos"] = [0.5, 64, 0.5]
                state.set_status(world.status())
                surface_return._confirm(state, surface_return._mine(state), (0, 64, 0))
                decision = RulePlanner(ledger=(goal,), target_goal=goal.id).choose_for_objective(state)
                self.assertIsNotNone(decision.skill, decision.reason)
                self.assertEqual(decision.skill.name, name)

    def test_pot_goal_returns_only_when_it_needs_surface_archaeology(self):
        goal = GoalSpec("pot_sherds", "饰纹陶罐", "T4", 30, DecoratedPotSherds.name, stage="graduated")
        for sherds, trial, expected in (
            (3, None, ReturnToSurface),
            (3, (150, 12, 0), ReturnToSurface),
            (3, (20, 12, 0), DecoratedPotSherds),
            (4, None, DecoratedPotSherds),
        ):
            with self.subTest(sherds=sherds, trial=trial):
                world = ExitWorld({(0, 19, 0): "stone", (0, 22, 0): "stone"}, {
                    "iron_pickaxe": 1, "brush": 1, "angler_pottery_sherd": sherds,
                }, start=(0.5, 20, 0.5))
                _, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("archaeology", (20, 62, 0))
                if trial:
                    memo.record_landmark("trial_chambers", trial)
                surface_return.remember_underground(state)

                decision = RulePlanner(ledger=(goal,), target_goal=goal.id).choose_for_objective(state)
                self.assertIsInstance(decision.skill, expected, decision.reason)

    def test_pot_goal_digs_a_visible_underground_pot_before_brushing(self):
        pot = (1, 41, 0)
        world = ExitWorld({(0, 39, 0): "stone", (0, 42, 0): "stone", pot: "decorated_pot"}, {
            "iron_pickaxe": 1, "brush": 1, "angler_pottery_sherd": 3,
        }, start=(0.5, 40, 0.5))
        ex, state = world.session()
        get_cached_blocks(ex, ((0, 41, 0), pot), state=state)
        memo_for(state).record_landmark("archaeology", (20, 62, 0))
        surface_return.remember_underground(state)
        goal = GoalSpec("pot_sherds", "饰纹陶罐", "T4", 30, DecoratedPotSherds.name, stage="graduated")
        decision = RulePlanner(ledger=(goal,), target_goal=goal.id).choose_for_objective(state)
        self.assertIsInstance(decision.skill, DecoratedPotSherds, decision.reason)
        self.addCleanup(decision.skill.abort)
        for _ in range(2):  # At most equip and dig before the first pot is cut.
            self.assertFalse(decision.skill.step(ex, state))
            if world.cuts:
                break
        self.assertEqual(world.cuts, [pot])

    def test_pillars_out_of_dry_pit_without_digging_or_confirming_the_bottom(self):
        for covered in (False, True):
            with self.subTest(covered=covered):
                world = PillarExitWorld(covered=covered)
                ex, state = world.session()
                surface_return.remember_underground(state)
                surface_return.observe_surface_return(ex, state)
                self.assertIsNone(surface_return.confirmed_surface(state))

                records = drive(ReturnToSurface(), ex, state)

                self.assertEqual(world.placed, [("cobblestone", (0, y, 0)) for y in range(56, 69)])
                self.assertEqual(world.cuts, [])
                self.assertEqual(world.moves, [PIT_EXIT])
                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(surface_return.confirmed_surface(state), (1, 69, 0))
                self.assertFalse(world.st["jumping"])

    def test_pillars_to_verified_covered_waypoint_then_continues_out(self):
        outside = (2.5, 70, 0.5)
        world = PillarExitWorld(covered=True)
        world.blocks.update({(1, 73, 0): "stone", (2, 69, 0): "stone"})
        world.blocks.update({(x, 70, z): "stone" for x, z in ((-1, 0), (0, 1), (0, -1))})
        world.edges.add((PIT_EXIT, outside))
        ex, state = world.session()
        mine_return.record_mine_trail(state, (outside, PIT_EXIT, PIT_BOTTOM), scope=state.world_scope())

        records = drive(ReturnToSurface(), ex, state)

        self.assertEqual(len(world.placed), 13)
        self.assertEqual(world.moves[-2:], [PIT_EXIT, outside])
        self.assertEqual(world.cuts, [])
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (2, 70, 0))

    def test_cut_pillar_reaches_surface_on_thirty_pick_uses(self):
        world = CutPillarWorld()
        ex, state = world.session()
        surface_return.remember_underground(state)

        records = drive(ReturnToSurface(), ex, state)

        self.assertEqual(world.cuts, [(0, y, 0) for y in range(42, 64)])
        self.assertEqual(world.placed, [("cobblestone", (0, y, 0)) for y in range(40, 64)])
        self.assertEqual(world.moves, [world.rim])
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (1, 64, 0))
        self.assertEqual(world.pick_left, 8)
        self.assertFalse(world.st["jumping"])

    def test_cut_pillar_rejoins_a_covered_known_landing(self):
        world = CutPillarWorld()
        tread, outside = (1.5, 50, 0.5), (2.5, 51, 0.5)
        for y in range(50, 54):
            world.blocks.pop((1, y, 0))
        world.blocks[2, 50, 0] = "stone"
        world.edges = {((0.5, 50, 0.5), tread), (tread, outside)}
        ex, state = world.session()
        mine_return.record_mine_trail(state, (outside, tread, world.bottom), scope=state.world_scope())

        records = drive(ReturnToSurface(), ex, state)

        self.assertEqual(world.cuts, [(0, y, 0) for y in range(42, 53)])
        self.assertEqual(world.moves, [tread, outside])
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (2, 51, 0))

    def test_cut_pillar_rejects_unsafe_column_and_insufficient_reserves(self):
        for stock, pick_left, hazard in (
            (40, 30, ((1, 43, 0), "water")),
            (40, 30, ((0, 58, 0), "gravel")),
            (40, 30, ((1, 55, 0), "sand")),
            (31, 30, None),
            (40, 29, None),
        ):
            with self.subTest(stock=stock, pick_left=pick_left, hazard=hazard):
                world = CutPillarWorld(stock=stock, pick_left=pick_left)
                if hazard:
                    world.blocks[hazard[0]] = hazard[1]
                ex, state = world.session()
                surface_return.remember_underground(state)

                with self.assertRaises(EnvBlocked):
                    drive(ReturnToSurface(), ex, state)

                self.assertFalse(any(x == z == 0 for _, (x, _, z) in world.placed))
                if hazard:
                    self.assertNotIn(hazard[0], world.cuts)
                self.assertIsNone(surface_return.confirmed_surface(state))

    def test_cut_pillar_uses_exact_wall_evidence_when_section_masks_it(self):
        world, gateway = CutPillarWorld(), _Gateway()
        gateway.position = list(world.bottom)
        gateway.blocks.update(world.blocks)
        wall = (1, 55, 0)
        gateway.section_names[wall] = "occluded"
        client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=15))
        self.addCleanup(client.session.close)
        client._call = gateway
        client.status()
        ex = SimpleNamespace(client=client)
        for material in ("stone", "sand"):
            with self.subTest(material=material):
                gateway.blocks[wall] = material
                client.invalidate_block_cache(wall)
                plans = list(mine_exit_steps.cut_pillar_landings(ex, (0, 40, 0), 24, [("stone_pickaxe", 30)]))
                self.assertEqual(bool(plans), material == "stone")

    def test_cut_pillar_falls_back_from_its_landing_when_wall_becomes_wet(self):
        class FloodAfterPad(CutPillarWorld):
            outside = (-0.5, 42, 0.5)

            def place(self, item, pos=None, *, stop_on=None):
                result = super().place(item, pos, stop_on=stop_on)
                if tuple(pos) == (0, 40, 0):
                    self.blocks[1, 44, 0] = "water"
                    for y in range(42, 64):
                        del self.blocks[-1, y, 0]
                    self.edges.add(((0.5, 41, 0.5), self.outside))
                return result

        world = FloodAfterPad()
        ex, state = world.session()
        surface_return.remember_underground(state)

        records = drive(ReturnToSurface(), ex, state)

        self.assertEqual([(x, y, z) for _, (x, y, z) in world.placed if x == z == 0], [(0, 40, 0)])
        self.assertFalse(world.st["jumping"])
        self.assertEqual(world.cuts, [(0, 42, 0), (0, 43, 0)])
        self.assertEqual(world.moves, [world.outside])
        self.assertEqual(records[-1]["op"], "surface_confirmed")

    def test_pillar_does_not_start_without_reserve_or_dry_clearance(self):
        for stock, overhead in ((14, None), (20, "water")):
            with self.subTest(stock=stock, overhead=overhead):
                world = PillarExitWorld(stock=stock, overhead=overhead)
                ex, state = world.session()
                surface_return.remember_underground(state)
                if overhead:
                    with self.assertRaises(EnvBlocked):
                        drive(ReturnToSurface(), ex, state)
                else:
                    drive(ReturnToSurface(), ex, state)
                self.assertEqual(world.placed, [])

    def test_nearby_hostile_blocks_pillar_even_with_armor(self):
        world = PillarExitWorld()
        world.st.update(armor_points=8, nearest_hostile={"name": "zombie", "dist": 7.9})
        ex, state = world.session()
        surface_return.remember_underground(state)

        drive(ReturnToSurface(), ex, state)

        self.assertEqual(world.placed, [])
        self.assertEqual(tuple(world.st["pos"]), PIT_BOTTOM)

    def test_rejected_pillar_does_not_confirm_the_trapped_bottom(self):
        class RefusedPlace(PillarExitWorld):
            def place(self, item, pos=None, *, stop_on=None):
                self.placed.append((item, tuple(pos)))
                raise ApiError("blocked_by_self", "jump window closed before placement")

        world = RefusedPlace()
        ex, state = world.session()
        surface_return.remember_underground(state)
        with self.assertRaises(EnvBlocked):
            drive(ReturnToSurface(), ex, state)
        self.assertEqual(world.placed, [("cobblestone", (0, 56, 0))])
        self.assertFalse(world.st["jumping"])
        self.assertIsNone(surface_return.confirmed_surface(state))

    def test_pillar_stops_after_interrupted_place_and_releases_jump(self):
        class HurtOnPlace(PillarExitWorld):
            def place(self, item, pos=None, *, stop_on=None):
                return {**super().place(item, pos, stop_on=stop_on), "interrupted_by": "hurt"}

        world = HurtOnPlace()
        ex, state = world.session()
        surface_return.remember_underground(state)
        with self.assertRaises(Replan) as interrupted:
            drive(ReturnToSurface(), ex, state)
        self.assertEqual(interrupted.exception.__cause__.code, "interrupted")
        self.assertEqual(world.placed, [("cobblestone", (0, 56, 0))])
        self.assertFalse(world.st["jumping"])
        self.assertIsNone(surface_return.confirmed_surface(state))

    def test_reconnects_beyond_four_hops_without_recrafting_healthy_pick(self):
        route = (START, *((0.5 - i, 58, 0.5) for i in range(1, 6)), (-5.5, 59, 0.5), (-6.5, 60, 0.5))
        table = (1, 59, 1)
        blocks = {**FLOOR, **{(x, 57, 0): "stone" for x in range(-5, 0)},
                  **{(x, 64, 0): "stone" for x in range(-6, 0)}, (-6, 58, 0): "stone", (-7, 59, 0): "stone",
                  (1, 58, 1): "stone", table: "crafting_table"}
        ingredients = {"stick": 2, "cobblestone": 3}
        for items, crafts in ((ingredients, ["stone_pickaxe"]), ({**ingredients, "stone_pickaxe": 1}, [])):
            with self.subTest(items=items):
                world = ExitWorld(blocks, items, route=route)
                ex, state = self.session(world, (ENTRY, *reversed(route)))
                skill = RulePlanner(ledger=(), min_verified="live").make_relocate_skill(state)
                self.assertIsInstance(skill, ReturnToSurface)
                self.assertEqual(drive(skill, ex, state)[-1]["op"], "surface_confirmed")
                self.assertEqual(world.moves[-len(route) + 1:], list(route[1:]))
                self.assertEqual([args["item"] for op, args in world.calls if op == "craft"], crafts)
                self.assertEqual(world.blocks[table], "crafting_table")

    def test_last_two_rocks_rejoin_the_open_mine_with_one_pick_use(self):
        start, landing, exit_pos = (0.5, 55, 0.5), (1.5, 56, 0.5), (2.5, 57, 0.5)
        wall = ((1, 56, 0), (1, 57, 0))

        class WornPickWorld(ExitWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                if self.items.get("stone_pickaxe"):
                    self.items.pop("stone_pickaxe")
                    return dict(result, tool="stone_pickaxe")
                return dict(result, tool="hand", warning="wrong tool; no drops")

        world = WornPickWorld(
            {(0, 54, 0): "stone", (0, 60, 0): "stone", (1, 55, 0): "stone",
             (2, 56, 0): "stone", (1, 60, 0): "stone", **dict.fromkeys(wall, "stone")},
            {"stone_pickaxe": 1, "iron_ingot": 3, "copper_ingot": 6, "stick": 4,
             "cobblestone": 354, "spruce_planks": 1},
            start=start, route=(start, landing, exit_pos),
        )
        world.pick_left = 1
        ex, state = world.session()
        mine_return.record_mine_trail(state, (exit_pos, landing, start), scope=state.world_scope())

        records = drive(ReturnToSurface(), ex, state)

        self.assertEqual([r["result"]["tool"] for r in records if r["op"] == "dig"], ["stone_pickaxe", "hand"])
        self.assertEqual(world.cuts, list(wall))
        self.assertEqual(world.moves[-2:], [landing, exit_pos])
        self.assertEqual(records[-1]["op"], "surface_confirmed")

    def test_last_flat_wall_reaches_a_real_worksite(self):
        landing, exit_pos = (1.5, 59, 0.5), (2.5, 60, 0.5)
        wall, table = ((1, 59, 0), (1, 60, 0)), (2, 60, 1)
        world = ExitWorld(
            {**FLOOR, **dict.fromkeys(wall, "stone"), (1, 58, 0): "stone",
             (0, 61, 0): "bedrock", (1, 64, 0): "stone", (2, 59, 0): "stone",
             (2, 64, 0): "stone", table: "crafting_table",
             (2, 62, 1): "bedrock",  # The recessed worksite is not an alternate stair.
             (3, 60, 0): "stone", (3, 61, 0): "stone"},
            {"cobblestone": 3, "stick": 2}, route=(START, landing, exit_pos, (3.5, 61, 0.5)),
        )
        ex, state = self.session(world)

        records = drive(ReturnToSurface(), ex, state)

        self.assertEqual(world.cuts, [*wall, (3, 61, 0)])
        self.assertEqual(world.moves[-3:], [landing, exit_pos, (3.5, 61, 0.5)])
        ops = [(r["op"], r.get("item")) for r in records]
        self.assertIn(("craft", "stone_pickaxe"), ops)
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(world.blocks[table], "crafting_table")

    def test_retry_does_not_open_a_second_wall_after_spending_the_hand_budget(self):
        landing, middle, next_landing, exit_pos = EAST, (2.5, 61, 0.5), (3.5, 62, 0.5), (4.5, 63, 0.5)
        first_wall, second_wall = ((1, 60, 0), (1, 61, 0)), ((3, 62, 0), (3, 63, 0))
        world = ExitWorld(
            {**FLOOR, **dict.fromkeys((*first_wall, *second_wall), "stone"),
             (1, 59, 0): "stone", (2, 60, 0): "stone", (3, 61, 0): "stone", (4, 62, 0): "stone",
             (1, 65, 0): "stone", (2, 65, 0): "stone"},
            route=(START, landing, middle, next_landing, exit_pos),
        )
        ex, state = self.session(world, (exit_pos, next_landing, middle, landing, START))
        rules = RulePlanner(ledger=(), min_verified="live")
        with self.assertRaises(EnvBlocked):
            drive(rules.choose(state).skill, ex, state)
        self.assertEqual(tuple(state.pos), middle)
        self.clock.return_value += 45
        surface_return.observe_surface_return(ex, state)
        with self.assertRaises(EnvBlocked):
            drive(rules.choose(state).skill, ex, state)
        self.assertEqual(world.cuts, list(first_wall))
        self.assertEqual([world.blocks[p] for p in second_wall], ["stone", "stone"])

    def test_no_pick_cuts_soft_step_after_hold_but_never_hard_block(self):
        world = ExitWorld({**FLOOR, (1, 59, 0): "stone", (1, 60, 0): "stone"})
        ex, state = self.session(world)
        rules = RulePlanner(ledger=(), min_verified="live")
        with self.assertRaises(EnvBlocked):
            drive(rules.choose(state).skill, ex, state)
        self.assertEqual(world.cuts, [])
        self.assertIsNone(rules.make_relocate_skill(state))
        world.blocks[1, 60, 0] = "dirt"
        world.edges.add((START, EAST))
        self.clock.return_value += 20
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(drive(rules.choose(state).skill, ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.cuts, [(1, 60, 0)])
        self.assertEqual(world.placed, [])

    def test_pad_uses_supported_column_outside_mine_route(self):
        world = ExitWorld({**FLOOR, (1, 58, 0): "stone"}, {"cobblestone": 1}, route=(START, EAST))
        ex, state = self.session(world, (ENTRY, (-0.5, 60, 0.5), START))
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.placed, [("cobblestone", (1, 59, 0))])

    def test_unconfirmed_cut_rechecks_then_finishes_padded_tread(self):
        cut = (1, 60, 0)
        off_center = (0.35, START[1], START[2])
        for broken_on_first_attempt in (True, False):
            with self.subTest(broken_on_first_attempt=broken_on_first_attempt):
                route = (off_center, EAST) if broken_on_first_attempt else (off_center, START, EAST)
                world = ExitWorld({**FLOOR, (1, 58, 0): "stone", cut: "dirt"},
                                  {"cobblestone": 1}, start=off_center, route=route)
                ex, state = self.session(world, (ENTRY, (-0.5, 60, 0.5), START))
                dig = world.dig
                attempts = []

                def lose_first_confirmation(pos, collect=True, *, stop_on=None):
                    attempts.append((tuple(pos), collect, stop_on))
                    if len(attempts) == 1:
                        if broken_on_first_attempt:
                            dig(pos, collect=collect, stop_on=stop_on)
                        raise ApiError("dig_unconfirmed", "server confirmation timed out")
                    if tuple(world.st["pos"]) != START:
                        raise ApiError("dig_unconfirmed", "position out of sync")
                    return dig(pos, collect=collect, stop_on=stop_on)

                with patch.object(world, "dig", side_effect=lose_first_confirmation), patch("time.sleep"):
                    records = drive(ReturnToSurface(), ex, state)

                self.assertEqual(attempts, [(cut, False, ("hurt", "death"))] * (1 if broken_on_first_attempt else 2))
                self.assertNotIn("mine_tread_failed", [r["op"] for r in records])
                self.assertEqual(world.placed, [("cobblestone", (1, 59, 0))])
                self.assertEqual(world.moves.count(START), 0 if broken_on_first_attempt else 1)
                self.assertEqual(world.moves[-1], EAST)
                self.assertFalse(surface_return._mine(state).failed_steps)
                self.assertEqual(records[-1]["op"], "surface_confirmed")

    def test_unconfirmed_cut_stops_after_one_retry_or_safety_preemption(self):
        origin, cut = (0, 59, 0), (1, 60, 0)
        step = mine_exit_steps.Step(cut, cuts=(cut,))
        for preempt in (False, True):
            with self.subTest(preempt=preempt):
                world = ExitWorld({**FLOOR, (1, 59, 0): "stone", cut: "dirt"}, route=(START, START))
                ex, state = world.session()
                guard = surface_return._Guard(ex, state)
                outcome = []

                def tread():
                    outcome.append((yield from mine_exit_steps.execute_step(guard, origin, step, set())))

                def pause(seconds):
                    if preempt and seconds == 0.2:
                        ex.emergency("抢占补挖")

                with (patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed", "still blocked")) as dig,
                      patch("time.sleep", side_effect=pause)):
                    if preempt:
                        with self.assertRaises(Replan) as err:
                            drive(tread(), ex)
                        self.assertEqual(base.failure(err.exception)[0], "interrupted")
                    else:
                        drive(tread(), ex)
                        self.assertEqual(outcome, [(origin, "凿阶未确认")])

                self.assertEqual(dig.call_count, 1 if preempt else 2)
                self.assertEqual(world.blocks[cut], "dirt")
                self.assertEqual(world.moves, [] if preempt else [START])

    def test_unconfirmed_treads_stop_after_four_even_after_retreat_but_not_after_progress(self):
        origin, first_cut = (0, 59, 0), (1, 60, 0)
        for dy in (0, -1, 1):
            with self.subTest(dy=dy):
                next_origin = (0, origin[1] + dy, 1) if dy else origin
                x, y, z = next_origin
                next_pos = mine_exit_steps.center(next_origin)
                second_cut, third_cut = (x - 1, y + 1, z), (x, y + 1, z + 1)
                corrected_pos = (5.5, 71, 2.5)
                terrain = {**FLOOR, (1, 59, 0): "stone", first_cut: "dirt",
                           (x, y - 1, z): "stone", (x - 1, y, z): "stone", second_cut: "dirt",
                           (x, y, z + 1): "stone", third_cut: "dirt"}
                world = ExitWorld(terrain, route=(START, START, next_pos, next_pos, mine_exit_steps.center(third_cut)))
                ex, state = world.session()
                guard = surface_return._Guard(ex, state)
                dig = world.dig
                attempts = []

                def dig_with_lost_confirmation(pos, **kwargs):
                    attempts.append(tuple(pos))
                    if len(attempts) <= 4:
                        raise ApiError("dig_unconfirmed", "server did not confirm the cut")
                    return dig(pos, **kwargs)

                def pause(_):
                    if dy <= 0 and len(attempts) == 4:
                        world.st["pos"] = list(corrected_pos)

                def cut(cell, target):
                    step = mine_exit_steps.Step(target, cuts=(target,))
                    return (yield from mine_exit_steps.execute_step(guard, cell, step, set()))

                def climb():
                    self.assertEqual((yield from cut(origin, first_cut)), (origin, "凿阶未确认"))
                    if dy:
                        self.assertEqual((yield from mine_exit_steps.execute_step(
                            guard, origin, mine_exit_steps.Step(next_origin), set())), (next_origin, None))
                    self.assertEqual((yield from cut(next_origin, second_cut)), (next_origin, "凿阶未确认"))
                    yield from cut(next_origin, third_cut)

                with patch.object(world, "dig", side_effect=dig_with_lost_confirmation), patch("time.sleep", pause):
                    if dy <= 0:
                        with self.assertRaisesRegex(Replan, "返表连续挖矿未确认，疑似服务端位置不同步"):
                            drive(climb(), ex)
                        self.assertEqual(attempts, [first_cut, first_cut, second_cut, second_cut])
                        self.assertEqual(tuple(state.pos), corrected_pos)
                    else:
                        drive(climb(), ex)
                        self.assertEqual(attempts, [first_cut, first_cut, second_cut, second_cut, third_cut])

    def test_failed_cut_recenter_does_not_blacklist_the_tread(self):
        cut, off_center = (1, 60, 0), (0.25, START[1], START[2])

        class UnreliableRecenterWorld(ExitWorld):
            def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
                if tuple(pos or ()) == START and false_receipt:
                    self.moves.append(START)
                    return {"pos": list(START)}  # Actual position in /status did not change.
                return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)

        for false_receipt in (False, True):
            with self.subTest(false_receipt=false_receipt):
                world = UnreliableRecenterWorld({**FLOOR, (1, 58, 0): "stone", cut: "dirt"},
                                                {"cobblestone": 1}, start=off_center)
                ex, state = self.session(world, (ENTRY, (-0.5, 60, 0.5), START))
                with (patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed", "position out of sync")) as dig,
                      patch("time.sleep"), self.assertRaises(Replan) as err):
                    drive(ReturnToSurface(), ex, state)

                self.assertEqual(base.failure(err.exception)[0], "replan" if false_receipt else "path_not_found")
                self.assertEqual(dig.call_count, 1)
                self.assertEqual(world.moves[-1], START)
                self.assertFalse(surface_return._mine(state).failed_steps)

    def test_failed_control_recenters_retries_and_then_uses_exact_move(self):
        off_center = (0.5, 59, 0.32)
        takeoffs = []

        class FailedPulseWorld(ExitWorld):
            def control(self, *, forward=None, **kwargs):
                if forward:
                    takeoffs.append(tuple(self.st["pos"]))
                return {"pos": list(self.st["pos"]), "moved": 0}

        world = FailedPulseWorld({**FLOOR, (1, 59, 0): "stone", (2, 59, 0): "stone"}, start=off_center,
                                 route=(off_center, START, EAST))
        ex, state = self.session(world)
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(takeoffs, [off_center, START])
        self.assertEqual(world.moves[-2:], [START, EAST])

    def test_recenters_away_from_unsupported_side_and_overhanging_rock(self):
        off_center = (0.5, 59, 0.8)
        takeoffs = []

        class CornerWorld(ExitWorld):
            def control(self, *, forward=None, jump=None, **kwargs):
                if forward and jump:
                    takeoffs.append(tuple(self.st["pos"]))
                    if tuple(self.st["pos"]) == START:
                        self.st["pos"] = list(EAST)
                return {"pos": list(self.st["pos"])}

        world = CornerWorld({**FLOOR, (1, 59, 0): "stone", (2, 59, 0): "stone", (0, 61, 1): "diorite"},
                            {"stone_pickaxe": 1}, start=off_center, route=(off_center, START))
        ex, state = self.session(world)
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(takeoffs, [START])
        self.assertEqual(world.moves[-1], START)
        self.assertEqual(world.cuts, [])
        self.assertEqual(world.placed, [])

    def test_preclears_dry_takeoff_roof_before_first_jump_but_not_below_fluid(self):
        roof = (0, 62, 0)
        takeoffs = []

        class RoofWorld(ExitWorld):
            def control(self, *, forward=None, jump=None, **kwargs):
                if forward and jump:
                    takeoffs.append(roof in self.blocks)
                    if roof not in self.blocks:
                        self.st["pos"] = list(EAST)
                return {"pos": list(self.st["pos"])}

        for overhead in ("air", "water", "gravel"):
            with self.subTest(overhead=overhead):
                takeoffs.clear()
                world = RoofWorld({**FLOOR, (1, 59, 0): "stone", (2, 59, 0): "stone",
                                   roof: "stone", (0, 63, 0): overhead}, {"stone_pickaxe": 1})
                ex, state = self.session(world)
                if overhead == "air":
                    self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                    self.assertEqual(world.cuts, [roof])
                    self.assertEqual(takeoffs, [False])
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(ReturnToSurface(), ex, state)
                    self.assertEqual(world.cuts, [])
                self.assertEqual(world.placed, [])

    def test_new_stair_preclears_roof_only_if_pick_covers_all_cuts(self):
        feet, roof = (1, 60, 0), (0, 62, 0)

        class LimitedPickWorld(ExitWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                inv["items"][0]["durability"][0] = remaining - len(self.cuts)
                return inv

        for remaining, cuts in ((8, [feet, roof]), (7, [feet])):
            with self.subTest(remaining=remaining):
                world = LimitedPickWorld({**FLOOR, (1, 59, 0): "stone", feet: "stone", roof: "stone"},
                                         {"stone_pickaxe": 1}, route=(START, EAST))
                ex, state = self.session(world)
                self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                self.assertEqual(world.cuts, cuts)
                self.assertEqual(world.moves[-1], EAST)

    def test_batches_four_known_open_treads_and_resumes_from_actual_landing(self):
        route = tuple((0.5 + i, 59 + i, 0.5) for i in range(5))
        blocks = {(i, 58 + i, 0): "stone" for i in range(5)}
        blocks.update({(i, 68, 0): "stone" for i in range(4)})

        class StairWorld(ExitWorld):
            def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
                if (tuple(self.st["pos"]), tuple(pos)) == (route[0], route[-1]):
                    self.moves.append(tuple(pos))
                    batch_requests.append((rng, timeout, stop_on))
                    if stop == "interrupted":
                        self.st["pos"] = list(route[2])
                        return {"pos": list(route[2]), "interrupted_by": "hurt"}
                    if stop == "stalled":
                        self.st["pos"] = list(route[2])
                        raise ApiError("stalled", "stopped on the middle tread")
                    self.st["pos"] = list(route[-1])
                    return {"pos": list(route[-1])}
                return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)

        for stop in (None, "interrupted", "stalled"):
            with self.subTest(stop=stop):
                batch_requests = []
                world = StairWorld(blocks, route=route)
                ex, state = self.session(world, tuple(reversed(route)))
                mine = surface_return._mine(state, create=True)
                mine.pending = True  # Exercise local ascent rather than old long-range anchors.
                if stop == "interrupted":
                    with self.assertRaises(Replan) as interrupted:
                        drive(ReturnToSurface(), ex, state)
                    self.assertEqual(interrupted.exception.__cause__.code, "interrupted")
                    self.assertEqual(world.moves, [route[-1]])
                    self.assertNotIn((4, 63, 0), mine.walked)
                    self.assertTrue(surface_return.return_pending(state))
                self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                self.assertEqual(batch_requests, [(0.4, 10, ("hurt", "death"))])
                self.assertEqual(world.moves, [route[-1], *route[3:]] if stop else [route[-1]])
                self.assertEqual(tuple(world.st["pos"]), route[-1])
                self.assertEqual(world.cuts, [])

    def test_deep_stairs_return_in_one_run_and_respect_total_tread_limit(self):
        for rises in (70, 128, 129):
            with self.subTest(rises=rises):
                route = tuple((i + 0.5, -58 + i, 0.5) for i in range(rises + 1))
                blocks = {(i, -59 + i, 0): "stone" for i in range(rises + 1)}
                blocks.update({(i, -54 + i, 0): "stone" for i in range(rises)})
                world = ExitWorld(blocks, start=route[0], route=route)
                ex, state = world.session()
                surface_return.remember_underground(state)

                if rises <= 128:
                    self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                    self.assertEqual(surface_return.confirmed_surface(state), (rises, -58 + rises, 0))
                else:
                    with self.assertRaisesRegex(Replan, "地下矿道尚未返表"):
                        drive(ReturnToSurface(), ex, state)
                    self.assertIsNone(surface_return.confirmed_surface(state))
                self.assertEqual(world.moves, list(route[1:129]))

    def test_no_net_climb_stops_after_48_treads_even_in_multi_hop_routes(self):
        blocks = {**FLOOR, (1, 58, 0): "stone", (1, 64, 0): "stone"}
        other = (1.5, 59, 0.5)
        world = ExitWorld(blocks, route=(START, other, START))
        ex, state = world.session()
        surface_return.remember_underground(state)
        route = (mine_exit_steps.Step((1, 59, 0)), mine_exit_steps.Step((0, 59, 0)))

        with patch.object(mine_exit_steps.StepSearch, "open_route", return_value=(route, None, False)):
            with self.assertRaisesRegex(Replan, "地下矿道尚未返表"):
                drive(ReturnToSurface(), ex, state)

        self.assertEqual(world.moves, [other, START] * 24)
        self.assertIsNone(surface_return.confirmed_surface(state))

    def test_landing_accepts_one_block_slip_after_original_sampling_window(self):
        clock = _FakeClock(initial=0)
        slipped = (1.5, 58, 0.5)

        class SlippingWorld(ExitWorld):
            def status(self, timeout=10):
                st = super().status(timeout)
                # Start at the end of a horizontal pulse. The next status samples
                # see the fall in progress until the lower tread catches it.
                return dict(st, on_ground=clock() >= 0.55,
                            pos=list(slipped if clock() >= 0.55 else (1.5, 58.5, 0.5)))

        world = SlippingWorld({(1, 57, 0): "stone"})
        ex, state = world.session()
        with patch.object(surface_return.time, "sleep", clock.sleep):
            _, cell = surface_return._Guard(ex, state).landing()
        self.assertEqual(cell, (1, 58, 0))

    def test_return_confirms_open_sky_while_standing_on_neighboring_floor(self):
        # G-1692 get_section (line 21943): west dirt overlaps the box; east is air.
        world = ExitWorld({(-25479, 76, -17866): "dirt"}, start=(-25477.9, 77, -17865.5))
        ex, state = world.session()
        surface_return.remember_underground(state)

        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (-25478, 77, -17866))
        self.assertFalse(surface_return.is_underground(state))
        self.assertFalse(world.moves)

    def test_landing_accepts_grounded_edge_beneath_a_mine_roof(self):
        world = ExitWorld({(-1, 22, 0): "stone", (0, 25, 0): "stone"}, start=(0.1, 23, 0.5))
        ex, state = world.session()

        _, cell = surface_return._Guard(ex, state).landing()

        self.assertEqual(cell, (0, 23, 0))
        self.assertIsNone(surface_return.confirmed_surface(state))
        self.assertFalse(world.moves)

    def test_full_block_workstations_support_diamond_and_underground_return(self):
        cell = (0, 59, 0)
        for station in ("furnace", "crafting_table", "blast_furnace", "smoker"):
            with self.subTest(station=station):
                world = ExitWorld({**FLOOR, (0, 58, 0): station, (1, 59, 0): "stone"},
                                  route=(START, EAST))
                ex, state = world.session()
                surface_return.remember_underground(state)

                self.assertTrue(diamond_site._standing(ex, cell))
                blocks = mine_exit_steps.read(ex, mine_exit_steps.stance_cells(cell))
                self.assertTrue(mine_exit_steps.footing(cell, blocks))
                self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                self.assertEqual(world.moves, [EAST])
                self.assertFalse(world.cuts or world.placed)

    def test_return_leaves_unlisted_floor_for_one_verified_level_neighbor(self):
        safe = (0.5, 59, -0.5)
        world = ExitWorld({
            (0, 58, 0): "glass", (0, 62, 0): "stone",
            (1, 58, 0): "water",
            (-1, 58, 0): "stone", (-1, 60, 0): "stone",
            (0, 57, 1): "stone",  # A drop, not a level landing.
            (0, 58, -1): "stone",
        }, route=(START, safe))
        ex, state = self.session(world)

        with patch.object(surface_return.time, "sleep"):
            records = drive(ReturnToSurface(), ex, state)

        self.assertEqual(world.moves, [safe])
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (0, 59, -1))
        self.assertFalse(world.cuts or world.placed)

    def test_return_parks_when_the_landing_recovery_move_cannot_land(self):
        world = ExitWorld({
            (0, 58, 0): "glass", (0, 62, 0): "stone",
            (1, 58, 0): "stone", (-1, 58, 0): "stone",
        })
        ex, state = self.session(world)

        with patch.object(surface_return.time, "sleep"), self.assertRaisesRegex(EnvBlocked, "落点不稳"):
            drive(ReturnToSurface(), ex, state)

        self.assertEqual(len(world.moves), 1)
        self.assertEqual(tuple(world.st["pos"]), START)
        self.assertIsNone(surface_return.confirmed_surface(state))

    def test_pending_return_cooldown_expires_without_route_or_inventory_change(self):
        world = ExitWorld({(-1, 22, 0): "stone", (0, 25, 0): "stone"}, start=(0.1, 23, 0.5))
        _, state = world.session()
        surface_return.remember_underground(state)
        surface_return._mine(state).pending = True
        rules = RulePlanner(ledger=(), min_verified="live")
        clock = _FakeClock()
        with _patch_clock(clock):
            ReturnToSurface().mark_failed(cooldown_s=1)
            decision = rules.choose(state)
            self.assertIsNone(decision.skill)
            self.assertTrue(decision.cooldown_blocked)
            self.assertAlmostEqual(decision.cooldown_remaining_s, 1.0)
            clock.sleep(1)
            self.assertIsInstance(rules.choose(state).skill, ReturnToSurface)

    def test_area_banned_pending_return_runs_local_work_without_exposed_ore(self):
        world = ExitWorld({**FLOOR, (1, 59, 0): "stone"}, {"stone_pickaxe": 1})
        ex, state = self.session(world)
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        with self.assertRaises(EnvBlocked) as failure:
            drive(ReturnToSurface(), ex, state)
        self.assertTrue(surface_return.return_pending(state))
        for _ in range(3):
            brake_ledger.record_failure(state, ReturnToSurface.name, "env_blocked", "env_blocked",
                                       str(failure.exception), failure.exception, now=self.clock())
        self.assertTrue(brake_ledger.area_banned(ReturnToSurface.name, state, now=self.clock()))

        decision = planner.select(state, [])

        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "mine_stone")
        self.assertNotEqual(decision.idle_wake_on, MINE_RETURN_WAKE)
        self.assertFalse(surface_return.return_pending(state))
        self.assertTrue(surface_return.is_underground(state))

    def test_area_banned_pending_return_still_dispatches_when_no_pick_can_be_made(self):
        _, state = self.session(ExitWorld(FLOOR))
        surface_return.remember_underground(state)
        surface_return._mine(state).pending = True
        for _ in range(3):
            brake_ledger.record_failure(state, ReturnToSurface.name, "replan", "stalled",
                                       "无安全短阶", None, now=self.clock())
        self.assertTrue(brake_ledger.area_banned(ReturnToSurface.name, state, now=self.clock()))
        planner = CampaignPlanner(ledger=(), clock=self.clock)

        decision = planner.select(state, [])

        self.assertIsInstance(decision.skill, ReturnToSurface)
        self.assertTrue(decision.brake_safety_return)

    def test_main_loop_retries_landing_hold_even_if_status_still_has_no_rest_cell(self):
        world = ExitWorld(FLOOR, start=START)
        world.st["on_ground"] = False
        ex, state = self.session(world)
        clock = _FakeClock()
        self.clock.side_effect = clock
        started = clock()
        with patch.object(surface_return.time, "sleep"), self.assertRaisesRegex(EnvBlocked, "落点不稳"):
            drive(ReturnToSurface(), ex, state)
        planner = CampaignPlanner(ledger=(), registry={ReturnToSurface.name: ReturnToSurface})
        loop = MainLoop(world, state, ex, planner, clock=clock, sleep=clock.sleep, log=lambda *_: None,
                        config=LoopConfig(idle_sleep_s=1, max_seconds=50, enable_monitor=False,
                                          enable_roadside_scan=False))
        attempts = []
        run = ReturnToSurface.run

        def record_retry(skill, ex, state):
            attempts.append(clock() - started)
            yield from run(skill, ex, state)

        with _patch_clock(clock), patch.object(ReturnToSurface, "run", record_retry):
            self.assertEqual(loop.run().stop_reason, "max_seconds_reached")
        self.assertEqual(attempts, [45.0])
        self.assertFalse(world.moves or world.cuts or world.placed)
        self.assertEqual(loop.failure_escalations, [])

    def test_return_rejects_edge_without_verified_open_dry_stance(self):
        for start, blocks in (
            ((-25477.9, 77, -17865.5), {(-25477, 76, -17866): "dirt"}),  # East is outside the box.
            ((0.7, 77, 0.5), {(1, 76, 0): "stone"}),  # Merely touching the neighbor.
            ((0.9, 77, 0.5), {(1, 76, 0): "water"}),
            ((0.9, 77, 0.5), {(1, 76, 0): "stone", (1, 78, 0): "stone"}),
        ):
            with self.subTest(start=start, blocks=blocks):
                world = ExitWorld(blocks, start=start)
                ex, state = world.session()
                with patch.object(surface_return.time, "sleep"), self.assertRaisesRegex(EnvBlocked, "落点不稳"):
                    drive(ReturnToSurface(), ex, state)
                self.assertIsNone(surface_return.confirmed_surface(state))
                self.assertFalse(world.moves)

    def test_parked_landing_confirms_surface_when_edge_support_appears(self):
        world = ExitWorld({}, start=(0.9, 77, 0.5))
        ex, state = world.session()
        with patch.object(surface_return.time, "sleep"), self.assertRaisesRegex(EnvBlocked, "落点不稳"):
            drive(ReturnToSurface(), ex, state)
        world.blocks[1, 76, 0] = "stone"
        self.clock.return_value += 15
        surface_return.observe_surface_return(ex, state)

        self.assertEqual(surface_return.confirmed_surface(state), (0, 77, 0))
        self.assertIsNone(surface_return.surface_return_hold(state))
        self.assertFalse(surface_return.is_underground(state))

    def test_parked_landing_resumes_underground_when_edge_support_appears(self):
        world = ExitWorld({(0, 25, 0): "stone"}, start=(0.1, 23, 0.5))
        ex, state = world.session()
        rules = RulePlanner(ledger=(), min_verified="live")
        with patch.object(surface_return.time, "sleep"), self.assertRaisesRegex(EnvBlocked, "落点不稳"):
            drive(ReturnToSurface(), ex, state)
        self.assertEqual(rules.choose(state).cooldown_remaining_s, 45.0)

        world.blocks[-1, 22, 0] = "stone"
        self.clock.return_value += 15
        surface_return.observe_surface_return(ex, state)

        self.assertIsNone(surface_return.confirmed_surface(state))
        self.assertIsInstance(rules.choose(state).skill, ReturnToSurface)

    def test_parked_landing_allows_retry_without_footing_on_move_or_deadline(self):
        for moved in (False, True):
            with self.subTest(moved=moved):
                self.clock.return_value = 100.0
                world = ExitWorld({}, start=(0.9, 77, 0.5))
                ex, state = world.session()
                rules = RulePlanner(ledger=(), min_verified="live")
                with patch.object(surface_return.time, "sleep"), self.assertRaisesRegex(EnvBlocked, "落点不稳"):
                    drive(ReturnToSurface(), ex, state)
                self.clock.return_value += 1 if moved else 44
                surface_return.observe_surface_return(ex, state)
                self.assertIsNotNone(surface_return.surface_return_hold(state))
                self.assertIsNone(rules.choose(state).skill)

                if moved:
                    world.st["pos"] = [1.5, 77, 0.5]
                    state.refresh_status(ex.client, max_age_s=0)
                else:
                    self.clock.return_value += 1
                surface_return.observe_surface_return(ex, state)

                self.assertIsNone(surface_return.surface_return_hold(state))
                self.assertIsNone(surface_return.confirmed_surface(state))
                self.assertIsInstance(rules.choose(state).skill, ReturnToSurface)

    def test_non_ascent_centers_when_target_borders_drop_or_player_is_drifting(self):
        class ControlWorld(ExitWorld):
            def control(self, *, forward=None, **kwargs):
                if forward:
                    self.st["pos"] = list(target)
                return {"pos": list(self.st["pos"])}

        for drop, speed, dy in ((True, 0.0, 0), (False, 0.6, 0), (True, 0.0, -1), (False, 0.0, 0)):
            with self.subTest(drop=drop, speed=speed, dy=dy):
                y = 59 + dy
                target = (1.5, y, 0.5)
                blocks = {**FLOOR, (1, y - 1, 0): "stone", (2, y - 1, 0): "stone", (1, y - 1, -1): "stone"}
                blocks[1, y - (2 if drop else 1), 1] = "stone"
                world = ControlWorld(blocks, route=(START, target))
                world.st["speed"] = speed
                ex, state = world.session()
                guard = surface_return._Guard(ex, state)
                dest = (1, y, 0)

                def tread():
                    actual, _ = yield from mine_exit_steps.execute_step(
                        guard, (0, 59, 0), mine_exit_steps.Step(dest), set())
                    self.assertEqual(actual, dest)

                with patch.object(ex, "move_to", wraps=ex.move_to) as move:
                    records = drive(tread(), ex, state)
                if drop or speed:
                    self.assertEqual([r["op"] for r in records], ["move_to"])
                    move.assert_called_once_with(
                        pos=list(target), rng=0, timeout=4, retries=0,
                        stop_on=("hurt", "death"))
                else:
                    self.assertTrue(records[0]["forward"])
                    move.assert_not_called()

    def test_dead_end_descends_to_an_unrecorded_column_then_opens_new_stair(self):
        lower, exit_pos = (0.5, 58, -0.5), (1.5, 59, -0.5)
        rock = (1, 60, -1)
        world = ExitWorld({**FLOOR, (0, 57, -1): "stone", (1, 58, -1): "stone", rock: "stone"},
                          {"stone_pickaxe": 1}, route=(START, lower, exit_pos))
        ex, state = self.session(world)
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.moves[-2:], [lower, exit_pos])
        self.assertEqual(world.cuts, [rock])
        self.assertEqual(world.placed, [])

    def test_water_above_takeoff_bypasses_rock_at_same_height_before_climbing(self):
        first, second, exit_pos = (1.5, 59, 0.5), (2.5, 59, 0.5), (3.5, 60, 0.5)
        first_wall = ((1, 59, 0), (1, 60, 0))
        second_wall = ((2, 59, 0), (2, 60, 0))
        blocks = {
            (0, 58, 0): "stone", (0, 61, 0): "granite", (-1, 61, 0): "water",
            (1, 58, 0): "stone", (1, 61, 0): "granite", (1, 61, -1): "water",
            (2, 58, 0): "stone", (2, 61, 0): "diorite", (3, 59, 0): "stone",
            **dict.fromkeys(first_wall, "granite"), **dict.fromkeys(second_wall, "diorite"),
        }
        for obstruction in ({}, {(2, 60, 1): "water"}, {(2, 58, 0): "air"}):
            with self.subTest(obstruction=obstruction):
                world = ExitWorld({**blocks, **obstruction}, {"stone_pickaxe": 1},
                                  route=(START, first, second, exit_pos))
                ex, state = self.session(world)
                if obstruction:
                    with self.assertRaises(EnvBlocked):
                        drive(ReturnToSurface(), ex, state)
                    self.assertEqual(world.cuts, [])
                    self.assertEqual(world.moves, [ENTRY])
                else:
                    records = drive(ReturnToSurface(), ex, state)
                    self.assertEqual(records[-1]["op"], "surface_confirmed")
                    self.assertEqual(world.cuts, [*first_wall, *second_wall, (2, 61, 0)])
                    self.assertEqual(world.moves, [ENTRY, first, second, exit_pos])

    def test_bypass_requires_one_stone_or_better_pick_with_24_uses(self):
        for stock, expected in (
            ([("wooden_pickaxe", 16), ("stone_pickaxe", 17)], False),
            ([("stone_pickaxe", 23), ("iron_pickaxe", 1)], False),
            ([("wooden_pickaxe", None)], False),
            ([("stone_pickaxe", 24)], True),
            ([("iron_pickaxe", None)], True),
        ):
            with self.subTest(stock=stock):
                self.assertIs(mine_exit_steps.has_bypass_pick_budget(stock), expected)

    def test_bypass_restock_accepts_iron_or_wood_at_a_reachable_table(self):
        table = (1, 60, 0)
        for materials, expected in (
            ({"cobblestone": 3, "iron_ingot": 3, "stick": 2}, "stone_pickaxe"),
            ({"iron_ingot": 3, "stick": 2, "stone_pickaxe": 1}, "iron_pickaxe"),
            ({"oak_planks": 3, "stick": 2}, "wooden_pickaxe"),
            ({"oak_planks": 3, "stick": 2, "wooden_pickaxe": 1}, None),
            ({"iron_ingot": 2, "stick": 2}, None),
        ):
            with self.subTest(materials=materials):
                world = ExitWorld({**FLOOR, table: "crafting_table"}, materials)
                world.pick_left = 7
                ex, state = world.session()
                station = mine_exit_supply.Supply(
                    ex, state, state.st, (), set(), set(), entries=(), approaches={}, for_bypass=True,
                )
                self.assertEqual(station.item, expected)
                job = station.at((0, 59, 0), actual=True)
                if expected:
                    self.assertEqual(job, mine_exit_supply.PickJob(table, "existing"))
                else:
                    self.assertIsNone(job)

    def test_worn_pick_restock_opens_six_column_bypass_beneath_water(self):
        route = tuple((x + 0.5, 45, 0.5) for x in range(7)) + ((7.5, 46, 0.5),)
        # Water beside an already-open foot cell rules out stopping after four columns,
        # without touching any cut in the complete bypass.
        walls = [(x, y, 0) for x in range(1, 7) for y in (45, 46) if (x, y) != (4, 45)]
        recess = (0, 46, -1)
        blocks = {
            **{(x, 44, 0): "stone" for x in range(7)},
            **{(x, 47, 0): "stone" for x in range(1, 7)},
            **{(x, 48, 0): "water" for x in range(6)},
            (4, 45, 1): "water",
            **dict.fromkeys(walls, "stone"),
            (0, 47, 0): "water", (7, 45, 0): "stone",
            **dict.fromkeys((recess, (0, 45, -1), (0, 47, -1),
                             (0, 46, -2), (1, 46, -1), (-1, 46, -1)), "stone"),
        }

        class BypassWorld(ExitWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for entry in inv["items"]:
                    if entry["name"] == "wooden_pickaxe":
                        entry["durability"] = [self.wood_left, 59]
                    elif entry["name"] == "stone_pickaxe" and entry["count"] == 2:
                        entry["count"] = 1
                if self.items["stone_pickaxe"] == 2:
                    inv["items"].append({"name": "stone_pickaxe", "count": 1, "slot": len(self.items),
                                         "durability": [131, 131]})
                return inv

        materials = {"spruce_log": 3, "stick": 4, "cobblestone": 423, "stone_pickaxe": 1}
        for stone_left, wood_left, restock in ((7, 6, True), (19, 0, False), (17, 16, True)):
            with self.subTest(stone_left=stone_left):
                world = BypassWorld(blocks, {**materials, "wooden_pickaxe": int(wood_left > 0)},
                                    start=route[0], route=route)
                world.pick_left = stone_left
                world.wood_left = wood_left
                ex, state = world.session()
                surface_return.remember_underground(state)
                records = drive(ReturnToSurface(), ex, state)

                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(world.moves, list(route[1:]))
                crafts = [args["item"] for op, args in world.calls if op == "craft"]
                self.assertEqual(crafts, ["spruce_planks", "crafting_table", "stone_pickaxe"] if restock else [])
                self.assertEqual(world.placed, [("crafting_table", recess)] if restock else [])
                self.assertEqual(world.cuts, ([recess, recess] if restock else []) + walls + [(6, 47, 0)])
                if restock:
                    restored = next(i for i, r in enumerate(records) if r["op"] == "mine_pick_restored")
                    first_move = next(i for i, r in enumerate(records) if r["op"] == "move_to")
                    self.assertLess(restored, first_move)
                    self.assertEqual(world.blocks.get(recess, "air"), "air")

    def test_sandstone_bypass_finds_stair_six_columns_away(self):
        route = tuple((x + 0.5, 58, 0.5) for x in range(7)) + ((7.5, 59, 0.5),)
        blocks = {(x, 57, 0): "sandstone" for x in range(7)}
        blocks.update({(x, 60, 0): "sandstone" for x in range(7)})
        blocks.update({(x, 61, 0): "sand" for x in range(6)})
        walls = [(x, y, 0) for x in range(1, 7) for y in (58, 59)]
        blocks.update(dict.fromkeys(walls, "sandstone"))
        blocks[7, 58, 0] = "sandstone"
        world = ExitWorld(blocks, {"stone_pickaxe": 1}, start=route[0], route=route)
        ex, state = world.session()
        surface_return.remember_underground(state)

        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.moves, list(route[1:]))
        self.assertEqual(world.cuts, [*walls, (6, 60, 0)])

    def test_sandstone_bypass_can_advance_without_a_stair_then_turn_out(self):
        route = tuple((x + 0.5, 58, 0.5) for x in range(5)) + (
            (4.5, 58, 1.5), (4.5, 58, 2.5), (4.5, 59, 3.5))
        blocks = {(x, y, 0): "sandstone" for x in range(6) for y in (57, 58, 59, 60)}
        blocks.update({(x, 61, 0): "sand" for x in range(6)})
        blocks.pop((0, 58, 0))
        blocks.pop((0, 59, 0))
        blocks.update({(4, y, z): "sandstone" for z in (1, 2) for y in (57, 58, 59, 60)})
        blocks.update({(4, 61, 1): "sand", (4, 58, 3): "sandstone"})
        # Keep the lateral-bypass fixture underground; a genuine exposed cap now has its own exit.
        blocks.update({(x, 70, 0): "stone" for x in range(6)})
        blocks[4, 70, 1] = "stone"
        for pick_left, obstruction, works in (
            (16, {}, True),
            (15, {}, False),
            (129, {(2, 59, -1): "water"}, False),
            (129, {(2, 60, 0): "sand"}, False),
            (129, {(2, 57, 0): "air"}, False),
        ):
            with self.subTest(pick_left=pick_left, obstruction=obstruction):
                world = ExitWorld({**blocks, **obstruction}, {"stone_pickaxe": 1}, start=route[0], route=route)
                world.pick_left = pick_left
                ex, state = world.session()
                surface_return.remember_underground(state)

                if works:
                    self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                    self.assertEqual(world.moves, list(route[1:]))
                    self.assertTrue(all(blocks[p] == "sandstone" for p in world.cuts))
                    self.assertEqual(world.blocks[4, 61, 0], "sand")
                else:
                    with self.assertRaises(EnvBlocked):
                        drive(ReturnToSurface(), ex, state)
                    self.assertEqual(world.moves, [])
                    self.assertEqual(world.cuts, [])

    def test_shallow_cut_loop_stays_parked_despite_changes_inside_the_same_band(self):
        low, mid, high = (0.5, 56, 0.5), (1.5, 57, 0.5), (2.5, 58, 0.5)
        first = ((0, 57, 1), (0, 58, 1))
        second = ((0, 57, -1), (0, 58, -1))
        world = ExitWorld({
            (0, 55, 0): "stone", (1, 56, 0): "stone", (2, 57, 0): "stone",
            (0, 62, 0): "bedrock", (1, 62, 0): "bedrock", (2, 62, 0): "bedrock",
            (0, 56, 1): "stone", **dict.fromkeys(first, "sandstone"),
        }, {"stone_pickaxe": 1}, start=high, route=(high, mid, low, mid, high))
        ex, state = world.session()
        rules = RulePlanner(ledger=(), min_verified="live")
        surface_return.remember_underground(state)

        with self.assertRaisesRegex(EnvBlocked, "无安全回连或可登短阶"):
            drive(rules.make_relocate_skill(state), ex, state)
        self.assertEqual(world.moves[:2], [mid, low])
        self.assertEqual(tuple(state.pos), high)
        self.assertCountEqual(world.cuts, first)

        world.blocks.update({(0, 56, -1): "stone", **dict.fromkeys(second, "sandstone")})
        self.clock.return_value += 45
        surface_return.observe_surface_return(ex, state)
        with self.assertRaisesRegex(EnvBlocked, "无安全回连或可登短阶"):
            drive(rules.make_relocate_skill(state), ex, state)
        self.assertEqual(tuple(state.pos), high)
        self.assertCountEqual(world.cuts, (*first, *second))

        # A nearby voxel edit, more inventory and a small displacement must not
        # turn the second short-tread failure into another immediate attempt.
        exit_pos = (2.5, 59, -0.5)
        world.blocks[2, 58, -1] = "stone"
        world.items["cobblestone"] = 1
        world.edges.add((high, exit_pos))
        attempted_moves = world.moves.copy()
        for elapsed, pos in ((15, high), (45, mid), (90, high), (119, high)):
            self.clock.return_value = 145 + elapsed
            world.st["pos"] = list(pos)
            state.set_status(world.status())
            surface_return.observe_surface_return(ex, state)
            self.assertTrue(surface_return.return_deferred(state))
            self.assertIsNone(rules.make_relocate_skill(state))
        self.assertEqual(world.moves, attempted_moves)
        self.assertCountEqual(world.cuts, (*first, *second))

        del world.blocks[2, 58, -1], world.items["cobblestone"]
        self.clock.return_value = 265
        surface_return.observe_surface_return(ex, state)
        self.assertTrue(surface_return.return_deferred(state))
        self.assertIsNone(rules.make_relocate_skill(state))

        world.blocks[2, 58, -1] = "stone"
        self.clock.return_value += 15
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(drive(rules.make_relocate_skill(state), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(tuple(state.pos), exit_pos)
        self.assertCountEqual(world.cuts, (*first, *second))

    def test_healthy_pick_and_no_dry_route_release_local_dispatch_until_terrain_changes(self):
        world = ExitWorld({(0, 58, 0): "stone", (0, 61, 0): "bedrock"}, {"iron_pickaxe": 1})
        ex, state = self.session(world)
        rules = RulePlanner(ledger=(), min_verified="live")
        with self.assertRaisesRegex(EnvBlocked, "工位：无需补镐"):
            drive(rules.make_relocate_skill(state), ex, state)
        self.clock.return_value += 45
        surface_return.observe_surface_return(ex, state)
        with self.assertRaisesRegex(EnvBlocked, "工位：无需补镐"):
            drive(rules.choose(state).skill, ex, state)

        local = type("LocalTask", (base.Skill,), {"name": "drop_junk", "goal": "local"})()
        with patch.object(rules, "expand_objective_skill", return_value=(local, "local")):
            self.clock.return_value += 120
            surface_return.observe_surface_return(ex, state)
            self.assertTrue(surface_return.is_underground(state))
            self.assertIs(rules.choose_for_objective(state).skill, local)
            self.assertIsNone(rules.make_relocate_skill(state))

        # Fresh dry geometry allows the previously deferred return to retake priority.
        world.blocks[0, 61, 0] = "granite"
        world.blocks[1, 59, 0] = "stone"
        world.edges.add((START, EAST))
        self.clock.return_value += 15
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(drive(rules.choose(state).skill, ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.cuts, [(0, 61, 0)])

    def test_repeated_open_tread_failure_allows_local_work_during_both_backoffs(self):
        self.enterContext(patch("mcagent.skills.action_cell_backoff.monotonic", side_effect=self.clock))
        world = ExitWorld({**FLOOR, (1, 59, 0): "stone"}, {"stone_pickaxe": 1})
        ex, state = self.session(world)
        rules = RulePlanner(ledger=(), min_verified="live")
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        with self.assertRaises(EnvBlocked):
            drive(rules.make_relocate_skill(state), ex, state)
        self.clock.return_value += 45
        surface_return.observe_surface_return(ex, state)
        with self.assertRaises(EnvBlocked):
            drive(rules.choose(state).skill, ex, state)

        self.clock.return_value += 89
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(planner.select(state, []).skill.name, "mine_stone")
        self.assertEqual(world.moves.count(EAST), 2)
        self.clock.return_value += 1
        surface_return.observe_surface_return(ex, state)
        with self.assertRaises(EnvBlocked):
            drive(rules.choose(state).skill, ex, state)
        self.assertEqual(world.moves.count(EAST), 3)
        world.edges.add((START, EAST))
        self.clock.return_value += 299
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(planner.select(state, []).skill.name, "mine_stone")
        self.clock.return_value += 1
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(drive(rules.choose(state).skill, ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.moves.count(EAST), 4)

    def test_second_failed_ascent_releases_dispatch_even_after_climbing_one_tread(self):
        world = ExitWorld({**FLOOR, (1, 59, 0): "stone", (1, 64, 0): "bedrock"}, {"stone_pickaxe": 1})
        ex, state = self.session(world)
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        with self.assertRaises(EnvBlocked):
            drive(planner.make_relocate_skill(state), ex, state)

        world.edges.add((START, EAST))
        self.clock.return_value += 45
        surface_return.observe_surface_return(ex, state)
        decision = planner.select(state, [])
        self.assertIsInstance(decision.skill, ReturnToSurface)
        with self.assertRaises(EnvBlocked):
            drive(decision.skill, ex, state)
        self.assertEqual(tuple(state.pos), EAST)

        decision = planner.select(state, [])
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "mine_stone")

    def test_parked_low_pick_retries_failed_tread_reachable_by_backtracking(self):
        pocket, exit_pos = (-0.5, 60, 0.5), (2.5, 61, 0.5)
        blocks = {(0, 58, 0): "stone", (0, 62, 0): "stone", (-1, 59, 0): "stone", (-1, 62, 0): "stone",
                  (-2, 60, 0): "stone", (-2, 61, 0): "stone", (1, 59, 0): "stone", (1, 63, 0): "stone",
                  (2, 60, 0): "stone"}

        class LastWearWorld(ExitWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for entry in inv["items"]:
                    if entry["name"] == "stone_pickaxe":
                        entry["durability"] = [1, 131]
                return inv

        world = LastWearWorld(blocks, {"stone_pickaxe": 1, "cobblestone": 3, "stick": 2},
                              route=(START, pocket, START, EAST, exit_pos))
        world.edges.remove((START, EAST))
        ex, state = self.session(world)
        rules = RulePlanner(ledger=(), min_verified="live")
        with self.assertRaisesRegex(EnvBlocked, r"stone_pickaxe=1（硬块 2）"):
            drive(rules.make_relocate_skill(state), ex, state)
        self.assertEqual(world.moves[-2:], [EAST, pocket])
        self.assertEqual(tuple(state.pos), pocket)

        world.edges.add((START, EAST))
        self.clock.return_value += 44
        surface_return.observe_surface_return(ex, state)
        self.assertIsNone(rules.choose(state).skill)
        self.clock.return_value += 1
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(drive(rules.choose(state).skill, ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.moves[-3:], [START, EAST, exit_pos])
        self.assertEqual(world.cuts, [])
        self.assertEqual(world.placed, [])

    def test_main_loop_wakes_parked_return_and_resumes_surface_dispatch(self):
        world = ExitWorld({**FLOOR, (1, 59, 0): "stone"}, {"stone_pickaxe": 1})
        ex, state = self.session(world)
        clock = _FakeClock()
        self.clock.side_effect = clock
        entry_time = clock()
        dispatched = []

        class SurfaceTask(base.Skill):
            name = "gather_wood"
            goal = "acq:wood"

            @classmethod
            def blocked(cls, _state):
                return "已完成地表任务" if dispatched else ""

            def run(self, _ex, observed):
                dispatched.append((clock() - entry_time, tuple(observed.pos)))
                yield base.rec("gathered")

        def sleep(seconds):
            clock.sleep(seconds)
            if clock() - entry_time >= 45.0:
                world.edges.add((START, EAST))

        planner = CampaignPlanner(mode="focus", focus_skill=SurfaceTask.name, ledger=(),
                                  registry={cls.name: cls for cls in (SurfaceTask, ReturnToSurface)})
        loop = MainLoop(world, state, ex, planner, clock=clock, sleep=sleep, log=lambda *_: None,
                        config=LoopConfig(idle_sleep_s=1, max_seconds=49, enable_monitor=False, enable_roadside_scan=False))
        with _patch_clock(clock):
            self.assertEqual(loop.run().stop_reason, "max_seconds_reached")
        self.assertEqual(world.moves.count(EAST), 2)
        self.assertEqual(dispatched, [(45.0, EAST)])
        self.assertEqual(loop.failure_escalations, [])

    def test_two_unresuppliable_holds_release_local_dispatch_until_evidence_changes(self):
        rocks = {(x, y, z): "stone" for x in range(-2, 3) for y in range(57, 64) for z in range(-2, 3)}
        del rocks[0, 59, 0], rocks[0, 60, 0]
        world = ExitWorld(rocks, {"stone_pickaxe": 1, "stick": 4, "cobblestone": 354, "spruce_planks": 1})
        world.pick_left = 1
        ex, state = self.session(world)
        rules = RulePlanner(ledger=(), min_verified="live")
        with self.assertRaises(EnvBlocked):
            drive(rules.make_relocate_skill(state), ex, state)
        self.assertTrue(surface_return.return_pending(state))
        self.clock.return_value += 45
        surface_return.observe_surface_return(ex, state)
        with self.assertRaises(EnvBlocked):
            drive(rules.choose(state).skill, ex, state)
        idle = rules.choose(state)
        self.assertIsNone(idle.skill)
        self.assertFalse(idle.env_stalled)
        self.assertEqual(idle.idle_wake_on, MINE_RETURN_WAKE)

        local = type("LocalTask", (base.Skill,), {"name": "drop_junk", "goal": "local"})()
        with (patch.object(rules, "choose_proactive_survival", return_value=PlanDecision(GatherWood(), "rule", "wood")),
              patch.object(rules, "expand_objective_skill", return_value=(local, "local"))):
            for _ in range(3):
                self.clock.return_value += 120
                surface_return.observe_surface_return(ex, state)
                self.assertIs(rules.choose_for_objective(state).skill, local)
                self.assertIsNone(rules.make_relocate_skill(state))
        self.assertFalse(surface_return.return_pending(state))
        self.assertTrue(surface_return.is_underground(state))
        self.assertFalse(world.cuts)
        world.items["crafting_table"] = 1
        self.clock.return_value += 15
        surface_return.observe_surface_return(ex, state)
        self.assertIsInstance(rules.choose(state).skill, ReturnToSurface)

    def test_resume_cannot_pathfind_down_to_old_anchor(self):
        resumed, exit_pos, old_anchor = (0.5, 65, 0.5), (1.5, 66, 0.5), (-3.5, 65.75, 0.5)
        world = ExitWorld({**FLOOR, (0, 68, 0): "stone", (1, 65, 0): "stone"})
        world.edges.update(((resumed, old_anchor), (resumed, exit_pos)))
        ex, state = self.session(world)
        with self.assertRaises(EnvBlocked):
            drive(ReturnToSurface(), ex, state)
        world.st["pos"] = list(resumed)
        state.set_status(world.status())
        surface_return.observe_surface_return(ex, state)

        def old_route(adapter, _state, **kwargs):
            yield base.rec("move_to", adapter.move_to(pos=old_anchor, rng=0))

        with patch.object(mine_return, "return_to_surface_from_mine", old_route):
            self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertNotIn(old_anchor, world.moves)
        self.assertEqual(world.moves[-1], exit_pos)

    def test_existing_reachable_table_allows_required_pick_to_be_made_in_place(self):
        table = (0, 59, 1)
        world = ExitWorld({**FLOOR, table: "crafting_table"}, {"stick": 2, "cobblestone": 3})
        ex, state = self.session(world)
        planner = CampaignPlanner(mode="focus", focus_skill="craft_gear", focus_args={"item": "stone_pickaxe"})
        self.assertIsInstance(planner.select(state, []).skill, ReturnToSurface)
        surface_return.observe_surface_return(ex, state)
        self.assertEqual(planner.select(state, []).skill.name, "craft_gear")

    def test_repair_in_narrow_mine_rechecks_empty_craft_before_one_retry(self):
        behind = (-0.5, 59, 0.5)
        head = (-1, 60, 0)
        blocks = {**FLOOR, (-1, 58, 0): "stone", (-1, 61, 0): "stone", (-1, 64, 0): "stone",
                  (1, 59, 0): "stone", (0, 61, 0): "stone", (1, 60, 0): "stone", (1, 61, 0): "stone"}

        class EmptyCraftWorld(ExitWorld):
            pick_crafts = 0

            def craft(self, item, count=1, *, stop_on=None):
                if item == "stone_pickaxe":
                    self.pick_crafts += 1
                    if self.pick_crafts == 1:
                        return {"crafted": item, "gained": 0, "used_table": True}
                return super().craft(item, count, stop_on=stop_on)

        world = EmptyCraftWorld(blocks, {"crafting_table": 1, "cobblestone": 3, "stick": 2}, route=(START, EAST))
        ex, state = self.session(world, (ENTRY, behind, START))
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.pick_crafts, 2)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(world.placed, [("crafting_table", head)])
        self.assertEqual(world.cuts[0], head)
        self.assertNotIn(head, world.blocks)

    def test_old_unreturned_failure_does_not_re_latch_after_verified_exit(self):
        world = ExitWorld({(0, 58, 0): "stone", (1, 58, 0): "stone"}, {"stone_pickaxe": 1})
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="gather_wood")
        failure = "gather_wood: 身处地下矿道且尚未沿主矿井返回地表"
        skill = planner.select(state, [failure]).skill
        self.assertIsInstance(skill, ReturnToSurface)
        self.assertEqual(drive(skill, ex, state)[-1]["op"], "surface_confirmed")
        world.st["pos"] = [1.5, 59, 0.5]
        state.set_status(world.status())
        self.assertIsInstance(planner.select(state, [failure]).skill, GatherWood)
        self.assertIsInstance(planner.select(state, [failure, failure]).skill, ReturnToSurface)

    def test_confirmed_surface_exempts_nearby_old_waypoints_until_descent(self):
        entry = (-25601.5, 72, 17931.5)
        surface, neighbor, lower = (-25604.5, 69, 17931.5), (-25605.5, 69, 17931.5), (-25606.5, 68, 17931.5)
        diagonal, outside = (-25608.5, 68, 17935.5), (-25609.5, 68, 17931.5)
        below, deep = (-25604.5, 67, 17931.5), (-25604.5, 66, 17931.5)
        world = ExitWorld({(-25607, 67, 17931): "grass_block"}, start=surface)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=deep, heading=(-1, 0))
        mine_return.record_mine_trail(
            state, (entry, surface, neighbor, lower, diagonal, outside, below, deep), scope=state.world_scope(),
        )
        # C-480 cannot rebase a trail that never crossed the confirmed exit.
        mine_return.record_mine_trail(state, (entry, neighbor, deep), scope=state.world_scope())
        surface_return._confirm(state, surface_return._mine(state, create=True), (-25605, 69, 17931))

        for pos, underground in (
            (neighbor, False), (lower, False), (diagonal, False), (outside, True),
            (below, True), (neighbor, False), (deep, True), (neighbor, True),
        ):
            with self.subTest(pos=pos, underground=underground):
                world.st["pos"] = list(pos)
                state.set_status(world.status())
                if pos == lower:
                    # The loop's wake probe must not reclassify this recorded hillside or re-anchor it.
                    surface_return.observe_surface_return(ex, state)
                self.assertIs(surface_return.is_underground(state), underground)

    def test_explicit_underground_evidence_overrides_even_the_confirmed_cell(self):
        world = ExitWorld({(0, 58, 0): "grass_block"})
        ex, state = world.session()
        surface_return._confirm(state, surface_return._mine(state, create=True), (0, 59, 0))

        surface_return.remember_underground(state)
        self.assertTrue(surface_return.is_underground(state))
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertFalse(surface_return.is_underground(state))

    def test_pending_return_is_not_exempt_on_the_old_surface_anchor(self):
        world = ExitWorld(FLOOR, start=(1.5, 61, 0.5))
        ex, state = self.session(world)
        surface_return._confirm(state, surface_return._mine(state, create=True), (1, 61, 0))
        world.st["pos"] = list(START)
        state.set_status(world.status())
        with self.assertRaises(EnvBlocked):
            drive(ReturnToSurface(), ex, state)

        world.st["pos"] = [1.5, 61, 0.5]
        state.set_status(world.status())
        self.assertTrue(surface_return.is_underground(state))

    def test_tread_gates_surface_choices_but_same_height_slope_does_not(self):
        entry = (30, 105, 48)
        slope, tread, branch = (36.3, 101, 47.7), (34.5, 101, 48.5), (34.5, 101, 50.5)
        roof = {(x, 105, z): "stone" for x in range(32, 37) for z in range(48, 53)}
        world = ExitWorld(roof, {"stone_pickaxe": 1, "oak_log": 2, "cobblestone": 16}, start=slope)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_pos=(76, 59, 48), heading=(1, 0))
        planner = CampaignPlanner(strategy="rule", ledger=(), min_verified="live")
        for pos in (slope, tread, branch):
            world.st["pos"] = list(pos)
            state.set_status(world.status())
            surface_return.observe_surface_return(ex, state)
            for proposal in (ScoutIsland(radius=36), GatherWood(), SurveyIsland()):
                with self.subTest(pos=pos, skill=proposal.name), patch.object(
                    planner, "_select_skill", return_value=PlanDecision(proposal, "rule", "test"),
                ):
                    selected = planner.select(state, []).skill
                    if pos != slope:
                        self.assertIsInstance(selected, ReturnToSurface)
                    else:
                        self.assertIs(selected, proposal)
            self.assertIsInstance(planner.make_relocate_skill(state), ScoutIsland if pos == slope else ReturnToSurface)

    def test_hurt_receipt_does_not_allow_next_dig_or_movement(self):
        class HurtOnDig(ExitWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                return {**super().dig(pos, collect=collect, stop_on=stop_on), "interrupted_by": "hurt"}

        world = HurtOnDig({**FLOOR, (1, 59, 0): "stone", (0, 61, 0): "dirt", (1, 60, 0): "dirt"}, route=(START, EAST))
        ex, state = self.session(world)
        with self.assertRaises(Replan) as interrupted:
            drive(ReturnToSurface(), ex, state)
        self.assertEqual(interrupted.exception.__cause__.code, "interrupted")
        self.assertEqual(world.cuts, [(0, 61, 0)])
        self.assertNotIn(EAST, world.moves)


class EscapeProgressTest(unittest.TestCase):
    def test_tier_needs_same_world_displacement_or_positive_progress(self):
        for name in ("scout_island", "survey_island", "emergency_escape"):
            for offset, gain, advancement, replan, switch, expected in (
                ((3, 0, 0), 0, False, False, False, 2),
                ((0, -4, 0), 0, False, False, False, 2),
                ((6, 0, 8), 0, False, False, False, 0),
                ((0, 4, 0), 0, False, True, False, 0),
                ((0, 0, 0), -1, False, False, False, 2),
                ((0, 0, 0), 1, False, False, False, 0),
                ((0, 0, 0), 0, True, False, False, 0),
                ((10, 4, 0), 1, True, False, True, 2),
            ):
                with self.subTest(name=name, offset=offset, gain=gain, advancement=advancement, switch=switch):
                    world = ExitWorld({}, {"bread": 1}, start=(0.5, 64, 0.5))
                    ex, state = world.session()
                    start = tuple(state.pos)
                    clock = _FakeClock()

                    class Move(base.Skill):
                        goal = "escape:progress"

                        def run(self, ex, state):
                            world.st["pos"] = [a + b for a, b in zip(start, offset)]
                            world.items["bread"] += gain
                            if advancement:
                                world.completed_advancements.append("minecraft:adventure/adventuring_time")
                            if switch:
                                world.st["dimension"] = "the_nether"
                            receipt = {"pos": [50.5, 80, 0.5]}  # Not the authoritative final position.
                            state.patch_action(receipt, action="move_to")
                            yield base.rec("move_to", receipt)
                            if replan:
                                raise Replan("remaining route blocked")

                    Move.name = name
                    planner = CampaignPlanner(mode="focus", focus_skill=name, registry={name: Move}, ledger=())
                    loop = MainLoop(world, state, ex, planner, clock=clock, sleep=clock.sleep, log=lambda *_: None,
                                    config=LoopConfig(idle_sleep_s=0, enable_monitor=False, enable_roadside_scan=False))
                    loop._failure_tier, loop.failure_tier_state = 2, "relocate"
                    loop._failure_tier_pos, loop._failure_tier_scope = start, loop._escape_scope()
                    with _patch_clock(clock), patch.dict(base._COOLDOWN, clear=True), patch.object(
                        planner, "select", side_effect=[PlanDecision(Move(), "rule", "escape"), PlanDecision(None, "idle", "end")],
                    ):
                        result = loop.run()
                    self.assertEqual(result.stop_reason, "idle:end")
                    self.assertEqual(loop._failure_tier, expected)
