from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.planner.skill_choice import menu
from mcagent.skills.shelter_site import evaluate_shelter_site, select_shelter_center
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


def _floor(cx, cz=0):
    return {(cx + x, 63, cz + z): "grass_block" for x in range(-2, 3) for z in range(-2, 3)}


class _CountedWorld(GridWorld):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reads = []

    def get_block(self, pos):
        self.reads.append(tuple(pos))
        return super().get_block(pos)


class _UnreachableEast(_CountedWorld):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.moves = []

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        self.moves.append((tuple(pos), timeout))
        if pos[0] > 0:
            code = "timeout" if len(self.moves) == 1 else "path_not_found"
            raise ApiError(code, "east site is unreachable")
        return super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)


class ShelterFastScanTests(unittest.TestCase):
    def test_official_mode_can_offer_and_schedule_spawn_shelter(self):
        world = GridWorld(items={"cobblestone": 48, "iron_pickaxe": 1})
        world.st.update(dimension="overworld", time_of_day=6000)
        _, state = world.session()

        with self.subTest("skill menu"):
            self.assertIn("- build_spawn_shelter(", menu(state, min_verified="live"))
        with self.subTest("rule planner"):
            decision = RulePlanner(min_verified="live").choose_proactive_survival(state)
            self.assertIsNotNone(decision)
            self.assertIsInstance(decision.skill, BuildSpawnShelter)
            self.assertEqual(decision.skill.args["mode"], "tier1_shelter")

    def test_hill_with_two_edits_stops_after_the_near_rings_and_reuses_reads(self):
        blocks = _floor(10)
        blocks[(10, 64, 0)] = "dirt"
        del blocks[(10, 63, 1)]
        blocks[(10, 62, 1)] = "dirt"
        world = _CountedWorld(blocks=blocks)
        ex, state = world.session()

        center = select_shelter_center(ex, state, "overworld")
        self.assertEqual(center, (10, 64, 0))
        self.assertLess(len(world.reads), 250)
        self.assertNotIn((18, 63, 0), world.reads)
        queries = len(world.reads)
        site = evaluate_shelter_site(ex, *center)
        self.assertEqual(site["edit_cost"], 2)
        self.assertEqual(site["trim_cells"], [(10, 64, 0)])
        self.assertEqual(site["pad_cells"], [(10, 63, 1)])
        self.assertEqual(len(world.reads), queries)
        self.assertNotIn((10, 62, 2), world.reads)  # No lower support read for a solid floor.

    def test_center_vetoes_water_bedrock_and_cliff_before_scanning_footprint(self):
        for below in ("water", "bedrock", "air"):
            with self.subTest(below=below):
                world = _CountedWorld(blocks=_floor(0) | {(0, 63, 0): below})
                ex, _ = world.session()
                self.assertIsNone(evaluate_shelter_site(ex, 0, 64, 0))
                self.assertLess(len(world.reads), 20)

    def test_roof_still_vetoes_fluid_and_existing_perimeter_station(self):
        for obstruction in ("lava", "chest"):
            with self.subTest(obstruction=obstruction):
                blocks = _floor(0) | {(2, 66, 2): obstruction}
                ex, _ = _CountedWorld(blocks=blocks).session()
                self.assertIsNone(evaluate_shelter_site(ex, 0, 64, 0))

    def test_four_edits_stop_after_radius_18_but_five_allow_a_farther_site(self):
        for edits in (4, 5):
            with self.subTest(edits=edits):
                blocks = _floor(0) | _floor(22) | {(x, 64, 1): "dirt" for x in range(-2, -2 + edits)}
                world = _CountedWorld(blocks=blocks)
                ex, state = world.session()
                center = select_shelter_center(ex, state, "overworld")
                self.assertIn((18, 63, 0), world.reads)
                if edits == 4:
                    self.assertEqual(center, (0, 64, 0))
                    self.assertNotIn((22, 63, 0), world.reads)
                else:
                    self.assertEqual(center, (22, 64, 0))

    def test_candidate_cap_returns_best_without_starting_another_site(self):
        blocks = _floor(0) | _floor(10) | {(1, 64, z): "dirt" for z in range(-2, 3)}
        world = _CountedWorld(blocks=blocks)
        ex, state = world.session()
        with patch("mcagent.skills.shelter_site._MAX_CANDIDATES", 1):
            self.assertEqual(select_shelter_center(ex, state, "overworld"), (0, 64, 0))
        self.assertNotIn((10, 63, 0), world.reads)

    def test_deadline_does_not_start_more_reads_inside_slow_candidate(self):
        blocks = _floor(0) | _floor(10) | {(1, 64, z): "dirt" for z in range(-2, 3)}
        world = _CountedWorld(blocks=blocks)
        ex, state = world.session()
        get_block = world.get_block
        now = 0.0

        def read(pos):
            nonlocal now
            self.assertLess(now, 15)
            if pos[0] >= 8:
                now += 5
            return get_block(pos)

        with (
            patch("mcagent.skills.shelter_site.monotonic", new=lambda: now),
            patch.object(world, "get_block", new=read),
        ):
            self.assertEqual(select_shelter_center(ex, state, "overworld"), (0, 64, 0))
        self.assertEqual(now, 15)
        self.assertNotIn((-10, 63, 0), world.reads)

    def test_three_blocked_approaches_switch_sites_without_retrying_the_timed_out_cluster(self):
        world = _UnreachableEast(blocks=_floor(10) | _floor(-10), items={"cobblestone": 64})
        ex, state = world.session()
        skill = BuildSpawnShelter(mode="tier1_shelter")

        steps = drive(skill, ex, state)

        skipped = next(i for i, step in enumerate(steps) if step.get("op") == "unreachable_site_skip")
        east_failures = [step for step in steps[:skipped] if step.get("op") == "shelter_approach_blocked"]
        self.assertEqual(len(east_failures), 3)
        east = [pos for pos, _ in world.moves if pos[0] > 0]
        self.assertEqual(len(east), 2)  # One of the three approaches was blocked before sending a request.
        self.assertTrue(all(timeout == 12 for _, timeout in world.moves))
        self.assertEqual(memo_for(state).get_camp(dimension="overworld")["pos"], [-10, 64, 0])
        self.assertEqual(skill.verify_done(state), "")
