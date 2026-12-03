import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError, Client
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import ocean_departure
from mcagent.skills import REGISTRY
from mcagent.skills.ocean_departure import DepartOceanSpawn
from mcagent.skills.terrain_view import TerrainView
from mcagent.skills.testing import GridWorld, drive


class Ocean(GridWorld):
    """Scripted action receipts; terrain goes through the real section decoder."""

    _block_cache_key = staticmethod(Client._block_cache_key)

    def __init__(self, trees=(), *, land=False, beach=False):
        super().__init__()
        self.st.update(dimension="overworld", time_of_day=3000, in_water=False, submerged=False, oxygen=20)
        self.trees = dict(trees)
        self.sections = []
        self.drowned = []
        self.land = land
        self.beach = beach
        self.stall = False
        self.tick = 1.0
        self.view = TerrainView(self, clock=lambda: self.tick)

    def session(self):
        ex, state = super().session()
        ex.log = lambda _: None
        state.terrain_view = self.view
        return ex, state

    def supports(self, name):
        return True

    def status(self, timeout=10):
        st = super().status(timeout)
        self.view.note_status(st, elapsed=0)
        return st

    def get_block(self, pos):
        raise AssertionError("departure must not scan with get_block")

    def get_section(self, *, section):
        self.sections.append(section)
        ox, oy, oz = (v * 16 for v in section)
        palette = ["air", "water", "stone", "sand"]
        data = []
        for y in range(oy, oy + 16):
            for z in range(oz, oz + 16):
                for x in range(ox, ox + 16):
                    if self.land and x >= 1 and y <= 63:
                        idx = 2
                    elif self.beach and x >= 65 and y <= 63:
                        idx = 3
                    elif y == 63 and abs(x) <= 1 and abs(z) <= 1:
                        idx = 2
                    else:
                        idx = 1 if y <= 62 else 0
                    if data and data[-1][0] == idx:
                        data[-1][1] += 1
                    else:
                        data.append([idx, 1])
        return dict(origin=[ox, oy, oz], size=[16] * 3, order="yzx", encoding="rle", palette=palette, data=data)

    def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
        rows = [{"name": name, "pos": list(pos)} for pos, name in self.trees.items()
                if name in types and math.dist(pos, self.st["pos"]) <= radius]
        return {"blocks": rows[:limit], "total": len(rows)}

    def get_entities(self, radius=32, types=None):
        return {"entities": [{"name": "drowned", "pos": p} for p in self.drowned
                             if math.dist(p, self.st["pos"]) <= radius]}

    def _arrive(self, x, z):
        dry = self.beach and x >= 65
        self.tick += 1.0
        self.st.update(pos=[x, 64.0 if dry else 62.8, z], in_water=not dry, on_ground=dry, submerged=False)
        return {"pos": self.st["pos"]}

    def move_to(self, x=None, z=None, y=None, *, entity_id=None, rng=1, pos=None, timeout=None,
                stop_on=None, allow_partial=False):
        self.calls.append(("move_to", {"x": x, "z": z, "allow_partial": allow_partial}))
        if self.stall:
            raise ApiError("path_not_found", "scripted water path miss")
        return self._arrive(x, z)

    def control(self, **keys):
        self.calls.append(("control", keys))
        x, y, z = self.st["pos"]
        if not keys.get("forward"):
            self.st.update(pos=[x, y + 0.5, z], submerged=False, oxygen=20)
            return {"pos": self.st["pos"]}
        yaw = keys["yaw"]
        return self._arrive(x - 2 * math.sin(yaw), z - 2 * math.cos(yaw))


class OceanDepartureTests(unittest.TestCase):
    def choose(self, world, *, exhausted=False, blocked=False):
        ex, state = world.session()
        planner = RulePlanner(REGISTRY, station_client=world)
        if blocked or exhausted:
            planner.record_environment_block(REGISTRY["gather_wood"](), EnvBlocked(
                "没有裸露原木", missing_predicate="exposed_log", searched_volume="半径 64", wake_on="chunk_moved",
            ), state)
        if exhausted:
            planner._env_recovery_counts[planner._env_recovery_cell(state)] = planner._max_env_recovery_per_cell
        return planner.choose(state), ex, state, planner

    def test_ocean_spawn_replaces_wood_attempt_and_exhausted_scout_budget(self):
        for blocked, exhausted in ((False, False), (True, False), (True, True)):
            with self.subTest(blocked=blocked, exhausted=exhausted):
                choice, _, _, _ = self.choose(Ocean(), blocked=blocked, exhausted=exhausted)
                self.assertEqual(choice.skill.name, DepartOceanSpawn.name)

    def test_wooded_shore_uses_normal_wood_route(self):
        choice, _, _, _ = self.choose(Ocean({(3, 64, 0): "oak_log"}.items(), land=True))
        self.assertEqual(choice.skill.name, "gather_wood")

    def test_nearest_far_log_beats_underwater_sand_and_hands_off_on_dry_land(self):
        world = Ocean({(74, 65, 0): "oak_log", (3, 59, 0): "sand"}.items(), beach=True)
        choice, ex, state, planner = self.choose(world, exhausted=True)
        drive(choice.skill, ex, state)
        x, z = 0.5, 0.5
        for name, args in world.calls:
            self.assertEqual(name, "move_to")
            self.assertTrue(args["allow_partial"])
            self.assertGreater(args["x"], x)
            self.assertLessEqual(math.hypot(args["x"] - x, args["z"] - z), 24.001)
            x, z = args["x"], args["z"]
        self.assertTrue(state.st["on_ground"])
        self.assertGreaterEqual(state.pos[0], 65)
        self.assertEqual(planner.choose(state).skill.name, "gather_wood")

    def test_unloaded_sections_do_not_prove_ocean(self):
        world = Ocean()
        with patch.object(world, "get_section", side_effect=ApiError("not_loaded", "missing")):
            choice, _, _, _ = self.choose(world)
        self.assertNotEqual(choice.skill.name, DepartOceanSpawn.name)

    def test_no_typed_land_scans_eight_sections_and_steers_to_bank(self):
        world = Ocean(beach=True)
        choice, ex, state, _ = self.choose(world)
        choice.skill.step(ex, state)
        self.assertEqual(len({(x, z) for x, y, z in world.sections if y == 3 and max(abs(x), abs(z)) >= 5}), 8)
        self.assertEqual(world.calls[0][0], "move_to")
        self.assertGreater(world.calls[0][1]["x"], 0.5)
        choice.skill.abort()

    def test_budget_rotates_blind_swim_and_new_cell_has_own_recovery_budget(self):
        world = Ocean()
        choice, ex, state, planner = self.choose(world, exhausted=True)
        with self.assertRaisesRegex(Replan, "600"):
            drive(choice.skill, ex, state, max_steps=40)
        end = tuple(state.pos)
        self.assertGreaterEqual(0.5 - end[2], 590)
        cell = planner._env_recovery_cell(state)
        self.assertEqual(planner._env_recovery_counts.get(cell, 0), 0)
        follow = planner.choose(state).skill
        self.assertEqual(follow.name, DepartOceanSpawn.name)
        follow.step(ex, state)
        self.assertGreater(state.pos[0], end[0])
        self.assertAlmostEqual(state.pos[2], end[2])
        follow.abort()

    def test_stalled_path_uses_control_and_does_not_paddle_towards_drowned(self):
        world = Ocean()
        world.stall = True
        choice, ex, state, _ = self.choose(world)
        choice.skill.step(ex, state)
        world.drowned = [(0.5, 63, -9.5)]
        choice.skill.step(ex, state)
        move, control = world.calls[:2]
        self.assertEqual(move[0], "move_to")
        self.assertEqual(control[0], "control")
        self.assertTrue(control[1]["jump"] and control[1]["forward"])
        self.assertGreater(abs(control[1]["yaw"]), 0.1)
        self.assertLess(state.pos[2], 0.5)
        choice.skill.abort()

    def test_low_oxygen_gets_vertical_control_before_more_swimming(self):
        world = Ocean()
        choice, ex, state, _ = self.choose(world)
        choice.skill.step(ex, state)
        world.st.update(pos=[0.5, 61.0, -20.0], submerged=True, oxygen=8)
        choice.skill.step(ex, state)
        name, keys = world.calls[-1]
        self.assertEqual(name, "control")
        self.assertTrue(keys["jump"])
        self.assertFalse(keys.get("forward"))
        choice.skill.abort()

    def test_short_time_slice_resumes_heading_until_160_blocks(self):
        world = Ocean()
        choice, ex, state, planner = self.choose(world)
        with patch.object(ocean_departure, "time", SimpleNamespace(
            monotonic=lambda: 360.0 if world.calls else 0.0,
        )):
            with self.assertRaisesRegex(Replan, "360 秒"):
                drive(choice.skill, ex, state)
        self.assertEqual(len(world.calls), 1)
        world.st.update(time_of_day=18000)
        state.set_status(world.status())
        x, _, z = state.pos
        follow = planner.choose(state).skill
        self.assertEqual(follow.name, DepartOceanSpawn.name)
        follow.step(ex, state)
        self.assertAlmostEqual(state.pos[0], x)
        self.assertLess(state.pos[2], z)
        follow.abort()

    def test_near_tree_prevents_departure_even_with_water_around_feet(self):
        choice, _, _, _ = self.choose(Ocean({(17, 64, 0): "oak_log"}))
        self.assertEqual(choice.skill.name, "gather_wood")

    def test_urgent_drowning_still_preempts_planned_night_swim(self):
        world = Ocean()
        choice, ex, state, planner = self.choose(world)
        choice.skill.step(ex, state)
        choice.skill.abort()
        world.st.update(time_of_day=18000, submerged=True, oxygen=4)
        state.set_status(world.status())
        self.assertEqual(planner.choose(state).skill.name, "emergency_escape")

    def test_campaign_dispatches_ocean_departure_before_attempting_prep_wood(self):
        world = Ocean()
        _, state = world.session()
        planner = CampaignPlanner(strategy="rule")
        planner.rules.station_client = world
        self.assertEqual(planner.select(state, []).skill.name, DepartOceanSpawn.name)
