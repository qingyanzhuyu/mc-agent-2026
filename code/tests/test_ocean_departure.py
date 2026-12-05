import math
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError, Client
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.strategy_async import clone_state_for_worker
from mcagent.planner.skill_choice import resolve_choice
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import ocean_departure
from mcagent.skills import REGISTRY
from mcagent.skills.base import failure
from mcagent.skills.ocean_departure import DepartOceanSpawn
from mcagent.skills.terrain_view import TerrainView
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class Ocean(GridWorld):
    """Scripted action receipts; terrain goes through the real section decoder."""

    _block_cache_key = staticmethod(Client._block_cache_key)

    def __init__(self, trees=(), *, land=False, beach=False, islet_radius=1, sand_height=None,
                 islet_material="stone", islet_substrate="water", origin=(0, 0), islet_top=63, mast=None):
        super().__init__(pos=(origin[0] + 0.5, islet_top + 1, origin[1] + 0.5))
        self.st.update(dimension="overworld", time_of_day=3000, in_water=False, submerged=False, oxygen=20)
        self.trees = dict(trees)
        self.mast = {} if mast is None else dict.fromkeys(mast, "spruce_log")
        self.trees.update(self.mast)
        self.sections = []
        self.drowned = []
        self.land = land
        self.sand_height = sand_height or (lambda x, z: 63 if beach and x >= 65 else 0)
        self.islet_radius = islet_radius
        self.origin = origin
        self.islet_top = islet_top
        self.islet_material = islet_material
        self.islet_substrate = islet_substrate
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
        palette.extend(name for name in (self.islet_material, self.islet_substrate) if name not in palette)
        if self.mast:
            palette.append("spruce_log")
        surface, substrate = palette.index(self.islet_material), palette.index(self.islet_substrate)
        data = []
        sand = {(x, z): self.sand_height(x, z) for z in range(oz, oz + 16) for x in range(ox, ox + 16)}
        for y in range(oy, oy + 16):
            for z in range(oz, oz + 16):
                for x in range(ox, ox + 16):
                    dx, dz = x - self.origin[0], z - self.origin[1]
                    if (x, y, z) in self.mast:
                        idx = len(palette) - 1
                    elif self.land and dx >= 1 and y <= 63:
                        idx = 2
                    elif 63 <= sand[x, z] and y <= sand[x, z]:
                        idx = 3
                    elif 60 <= y <= self.islet_top and max(abs(dx), abs(dz)) <= self.islet_radius:
                        idx = surface if y >= min(63, self.islet_top) else substrate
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
        height = self.sand_height(x, z)
        dry = height >= 63
        self.tick += 1.0
        self.st.update(pos=[x, height + 1.0 if dry else 62.8, z], in_water=not dry, on_ground=dry, submerged=False)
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


class HitOcean(Ocean):
    def __init__(self, *, hp=14, hit_again=False):
        super().__init__({(74, 65, 0): "oak_log"}, beach=True, islet_radius=-1)
        self.st.update(pos=[0.5, 62.8, 0.5], in_water=True, on_ground=False)
        self.hit_hp = hp
        self.hit_again = hit_again
        self.action_starts = []

    def session(self):
        ex, state = super().session()
        ocean_departure._search(state).departed = True
        return ex, state

    def get_entities(self, radius=32, types=None):
        mob = {"name": "skeleton", "pos": [14.0, 62.8, 0.5]}
        # It only appears after the first action, east of the post-hit position.
        return {"entities": [mob] if len(self.calls) == 1 and (types is None or mob["name"] in types) else []}

    def move_to(self, x, z, **args):
        self.action_starts.append(tuple(self.st["pos"]))
        if not self.calls:
            self.calls.append(("move_to", {"x": x, "z": z, **args}))
            self._arrive(10.5, 0.5)
            self.st["health"] = self.hit_hp
            raise ApiError("interrupted", "hit in water", {"cause": "hurt", "health": self.hit_hp})
        return super().move_to(x, z, **args)

    def control(self, **keys):
        self.action_starts.append(tuple(self.st["pos"]))
        result = super().control(**keys)
        if len(self.calls) == 2 and self.hit_again:
            self.st["health"] = 10
            result.update(interrupted_by="hurt", health=10)
        return result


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

    def test_carrying_wood_after_reconnect_departs_before_daytime_scout_stall(self):
        for reason in ("pit_exit_or_inventory_changed", "cell_or_inventory_changed", "dry_ground"):
            with self.subTest(wake_on=reason):
                x, z = 17927, -25593
                world = Ocean({(x + 74, 65, z): "oak_log"}, origin=(x, z), islet_top=64,
                              sand_height=lambda a, _: 63 if a >= x + 65 else 0)
                world.items.update(birch_log=4, stone_pickaxe=1, stone_sword=1, furnace=1, cobblestone=3)
                wet = reason == "dry_ground"
                if wet:
                    world.st.update(pos=[x + 2.5, 62.8, z + 0.5], in_water=True, on_ground=False)
                ex, state = world.session()
                planner = RulePlanner(REGISTRY, target_goal="smelt_iron", station_client=world)
                planner.record_environment_block(REGISTRY["smelt_iron"](), EnvBlocked(
                    "采铁站位被挂起", missing_predicate="dry_stance" if wet else "exposed_iron",
                    searched_volume="当前站位", wake_on=reason if wet else "chunk_moved",
                ), state)
                if not wet:
                    planner.record_environment_block(REGISTRY["scout_island"](), EnvBlocked(
                        "近场未找到安全新陆地", missing_predicate="safe_scout_route",
                        searched_volume="可见陆地及近场落脚点", wake_on=reason,
                    ), state)
                    self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")
                choice = planner.choose(state)
                self.assertIsInstance(choice.skill, DepartOceanSpawn)
                self.assertTrue(choice.environment_recovery)
                self.assertFalse(choice.env_stalled)
                self.addCleanup(choice.skill.abort)
                choice.skill.step(ex, state)
                choice.skill.step(ex, state)
                self.assertTrue(state.st["in_water"])
                self.assertGreater(state.pos[0], x + 2.5)
                choice.skill.abort()
                self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")

    def test_swimmer_drifted_from_raised_islet_can_depart_and_land(self):
        for wood in (0, 4):
            with self.subTest(wood=wood):
                world = Ocean({(74, 65, 0): "oak_log", (-44, 53, 16): "jungle_log", (13, 48, -6): "coal_ore"},
                              beach=True, islet_top=64)
                world.items["birch_log"] = wood
                world.st.update(pos=[7.8, 62.8, -15.8], in_water=True, on_ground=False)
                ex, state = world.session()
                drive(DepartOceanSpawn(), ex, state)
                self.assertFalse(state.st["in_water"])
                self.assertGreaterEqual(state.pos[0], 65)

    def test_drift_recovery_prioritizes_observed_spawn_without_ignoring_distance(self):
        for dx, dz in ((18, 0), (-18, 0), (0, 18), (0, -18), (19, 0)):
            with self.subTest(dx=dx, dz=dz):
                world = Ocean(islet_radius=0, islet_top=64)
                world.items["birch_log"] = 4
                world.st.update(pos=[dx + 0.5, 62.8, dz + 0.5], in_water=True, on_ground=False)
                _, state = world.session()
                memo_for(state).set_spawn((0.5, 65.0, 0.5))
                self.assertEqual(DepartOceanSpawn.confirmed_block(state) == "", dx != 19)

    def test_drift_recovery_requires_isolated_platform_and_no_nearby_logs(self):
        for world in (
            Ocean(islet_radius=-1),
            Ocean(islet_radius=-1, sand_height=lambda x, z: 64 if z >= 0 else 0),
            Ocean({(55, 64, 0): "birch_log"}, islet_top=64),
        ):
            with self.subTest(land=world.islet_radius, logs=world.trees):
                world.st.update(pos=[7.8, 62.8, -15.8], in_water=True, on_ground=False)
                _, state = world.session()
                self.assertNotEqual(DepartOceanSpawn.confirmed_block(state), "")

    def test_carrying_wood_does_not_depart_from_a_continuous_coast(self):
        for world in (
            Ocean({(10, 64, 1): "birch_log"}, land=True),
            Ocean(sand_height=lambda x, z: 63 if (z == 0 and x >= 0) or x >= 8 else 0),
        ):
            with self.subTest(trees=world.trees):
                world.items.update(birch_log=4, stone_pickaxe=1, stone_sword=1, furnace=1, cobblestone=3)
                _, state = world.session()
                planner = RulePlanner(REGISTRY, target_goal="smelt_iron", station_client=world)
                planner.record_environment_block(REGISTRY["smelt_iron"](), EnvBlocked(
                    "未找到裸铁", missing_predicate="exposed_iron",
                    searched_volume="当前区块", wake_on="chunk_moved",
                ), state)
                planner.record_environment_block(REGISTRY["scout_island"](), EnvBlocked(
                    "探索反复落在同一凹坑", missing_predicate="safe_scout_route",
                    searched_volume="可见陆地及近场落脚点", wake_on="pit_exit_or_inventory_changed",
                ), state)
                self.assertTrue(DepartOceanSpawn.confirmed_block(state))
                self.assertNotIsInstance(planner.choose(state).skill, DepartOceanSpawn)
                ocean_departure._search(state).departed = True
                self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_carrying_wood_does_not_depart_from_a_resource_bearing_islet(self):
        for resource in ("birch_log", "iron_ore"):
            with self.subTest(resource=resource):
                world = Ocean({(1, 64, 0): resource})
                world.items["birch_log"] = 4
                _, state = world.session()
                self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_getting_wood_mid_swim_does_not_abort_the_existing_search(self):
        world = Ocean()
        choice, ex, state, planner = self.choose(world)
        with patch.object(ocean_departure, "time", SimpleNamespace(
            monotonic=lambda: 360.0 if world.calls else 0.0,
        )):
            with self.assertRaisesRegex(Replan, "360 秒"):
                drive(choice.skill, ex, state)
        world.items["birch_log"] = 4
        state.set_inventory(world.inventory())
        world.st.update(time_of_day=18000)
        state.set_status(world.status())
        follow = planner.choose(state)
        self.assertIsInstance(follow.skill, DepartOceanSpawn)
        self.addCleanup(follow.skill.abort)
        z = state.pos[2]
        follow.skill.step(ex, state)
        self.assertLess(state.pos[2], z)

    def test_carrying_wood_does_not_start_a_fresh_departure_at_night(self):
        world = Ocean()
        world.items["birch_log"] = 4
        world.st.update(time_of_day=18000)
        _, state = world.session()
        self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_stalled_iron_opening_with_wood_leaves_sea_level_ice_for_wooded_shore(self):
        world = Ocean({(74, 65, 0): "spruce_log", (2, 13, 2): "oak_log"}, beach=True,
                      islet_radius=12, islet_material="ice", islet_top=62)
        world.items.update(spruce_log=1, spruce_planks=2, stone_pickaxe=1, stone_sword=1, furnace=1)
        ex, state = world.session()
        planner = RulePlanner(REGISTRY, ledger=(replace(GOAL_MAP["smelt_iron"], prereq_goals=()),),
                              target_goal="smelt_iron", station_client=world)
        planner.record_environment_block(REGISTRY["smelt_iron"](), EnvBlocked(
            "探铁未找到可作业的干燥实底", missing_predicate="dry_ground",
            searched_volume="当前落点", wake_on="cooldown", retry_after_s=120,
        ), state)
        planner.record_environment_block(REGISTRY["scout_island"](), EnvBlocked(
            "探索反复落在同一凹坑", missing_predicate="safe_scout_route",
            searched_volume="可见陆地", wake_on="pit_exit_or_inventory_changed",
        ), state)

        choice = planner.choose(state)
        self.assertIsInstance(choice.skill, DepartOceanSpawn, choice.reason)
        drive(choice.skill, ex, state)
        self.assertGreaterEqual(state.pos[0], 65)
        self.assertTrue(state.st["on_ground"])
        self.assertFalse(state.st["in_water"])

    def test_equipped_ice_recovery_rejects_solid_substrate_nearby_shore_and_local_resources(self):
        for substrate, shore, trees in (
            ("stone", False, {}),
            ("water", True, {}),
            ("water", False, {(2, 65, 2): "spruce_log"}),
        ):
            with self.subTest(substrate=substrate, shore=shore, trees=trees):
                world = Ocean(trees, land=shore, islet_radius=12, islet_top=62,
                              islet_material="ice", islet_substrate=substrate)
                world.items["spruce_log"] = 1
                _, state = world.session()
                self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_woodless_sea_ice_departs_across_ice_and_swims_to_wooded_shore(self):
        for ice, substrate in (("ice", "water"), ("packed_ice", "water"),
                               ("blue_ice", "water"), ("packed_ice", "packed_ice")):
            with self.subTest(ice=ice, substrate=substrate):
                world = Ocean({(74, 65, 0): "oak_log"}, beach=True, islet_radius=12,
                              islet_material=ice, islet_substrate=substrate)
                choice, ex, state, _ = self.choose(world)
                self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")
                self.assertEqual(choice.skill.name, DepartOceanSpawn.name)
                choice.skill.step(ex, state)
                self.assertEqual(world.calls[0][0], "move_to")
                self.assertGreater(state.pos[0], 13)
                self.assertAlmostEqual(state.pos[2], 0.5)
                self.assertTrue(world.st["in_water"])
                drive(choice.skill, ex, state)
                self.assertTrue(state.st["on_ground"])
                self.assertGreaterEqual(state.pos[0], 65)

    def test_at_night_failed_local_wood_probe_hands_off_to_departure_without_waiting(self):
        world = Ocean(islet_radius=12, islet_material="ice")
        world.st.update(time_of_day=18000)
        choice, ex, state, planner = self.choose(world)
        self.assertEqual(choice.skill.name, "gather_wood")
        with self.assertRaises(EnvBlocked) as caught:
            drive(choice.skill, ex, state)
        self.assertEqual(caught.exception.wake_on, "day")
        planner.record_environment_block(choice.skill, caught.exception, state)
        self.assertFalse(world.calls)
        departure = planner.choose(state).skill
        self.assertEqual(departure.name, DepartOceanSpawn.name)
        self.addCleanup(departure.abort)
        departure.step(ex, state)
        self.assertLess(state.pos[2], -12)
        self.assertTrue(world.st["in_water"])

    def test_night_emergency_landing_blocks_ocean_reentry(self):
        world = Ocean(islet_radius=12, islet_material="ice")
        world.st.update(time_of_day=18000)
        _, state = world.session()
        self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")
        state.set_status({**world.st, "in_water": True, "on_ground": False})
        state.note_night_water_escape()
        state.set_status(world.st)

        self.assertIn("返岸冷却", DepartOceanSpawn.confirmed_block(state))

    def test_ice_without_water_below_does_not_prove_an_islet_on_solid_land(self):
        for substrate, shore in (("stone", False), ("packed_ice", True)):
            with self.subTest(substrate=substrate, shore=shore):
                _, state = Ocean(land=shore, islet_radius=12, islet_material="packed_ice",
                                 islet_substrate=substrate).session()
                self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_ice_probe_rechecks_for_logs_out_to_64_only_after_cache_expires(self):
        for log_x in (31, 63):
            with self.subTest(log_x=log_x):
                world = Ocean(islet_radius=12, islet_material="ice")
                _, state = world.session()
                with patch.object(ocean_departure, "time", SimpleNamespace(monotonic=lambda: world.tick)):
                    self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")
                    world.trees[(log_x, 64, 0)] = "oak_log"
                    world.tick += 1
                    self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")
                    world.tick += 1
                    world.status()
                    self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_ice_probe_requires_a_successful_log_scan(self):
        world = Ocean(islet_radius=12, islet_material="ice")
        _, state = world.session()
        with patch.object(world, "find_blocks", side_effect=ApiError("timeout", "scan unavailable")):
            self.assertTrue(DepartOceanSpawn.confirmed_block(state))

    def test_short_wooded_landing_blocks_redispatch_locally_for_120_seconds(self):
        world = Ocean({(32, 64, 0): "oak_log"}, origin=(15, 0),
                      sand_height=lambda x, z: 63 if 16 <= x < 17 and abs(z) <= 1 else 0)
        with patch.object(ocean_departure, "time", SimpleNamespace(monotonic=lambda: world.tick)):
            choice, ex, state, planner = self.choose(world)
            self.assertIsInstance(choice.skill, DepartOceanSpawn)
            # The gateway reports success on the adjacent dry block across a chunk boundary.
            with patch.object(world, "move_to", side_effect=lambda *_, **__: {
                "pos": world._arrive(16.4, 0.5)["pos"], "partial": True,
            }):
                with self.assertRaises(EnvBlocked) as raised:
                    drive(choice.skill, ex, state)
            self.assertAlmostEqual(state.pos[0], 16.4)
            self.assertEqual(raised.exception.retry_after_s, 120)
            planner.record_environment_block(choice.skill, raised.exception, state)
            self.assertEqual(planner.choose(state).skill.name, "gather_wood")

            def position(x):
                world.st["pos"] = [x, 64, 0.5]
                state.set_status(world.status())
                planner.refresh_environment_blocks(state)
                return planner.environment_block(DepartOceanSpawn.goal)

            world.tick += 119
            self.assertIsNotNone(position(19.5))  # Exactly four blocks from the attempt start.
            self.assertIsNone(position(19.6))
            self.assertIsNotNone(position(16.4))  # Leaving the area did not erase its cooldown.
            world.tick += 1
            self.assertIsNone(position(15.5))
            self.assertIsInstance(planner.choose(state).skill, DepartOceanSpawn)

    def test_three_block_net_move_can_complete_on_wooded_shore(self):
        world = Ocean({(17, 64, 0): "oak_log"}, sand_height=lambda x, z: 63 if 3 <= x <= 4 and abs(z) <= 1 else 0)
        choice, ex, state, _ = self.choose(world)
        self.assertIsInstance(choice.skill, DepartOceanSpawn)
        with patch.object(world, "move_to", side_effect=lambda *_, **__: world._arrive(3.5, 0.5)):
            drive(choice.skill, ex, state)
        self.assertEqual(state.pos[0], 3.5)
        self.assertTrue(state.st["on_ground"])

    def test_local_restarts_suspend_departure_only_after_five_within_a_minute(self):
        for gap in (0, 12):
            with self.subTest(gap=gap):
                world = Ocean({(17, 64, 0): "oak_log"},
                              sand_height=lambda x, z: 63 if 0 <= x < 2 and 0 <= z < 1 else 0)
                with (patch.object(ocean_departure, "time", SimpleNamespace(monotonic=lambda: world.tick)),
                      patch.object(world, "move_to", side_effect=lambda *_, **__: world._arrive(
                          1.4 if world.st["pos"][0] == 0.5 else 0.5, 0.5,
                      ))):
                    _, ex, state, planner = self.choose(world)
                    for _ in range(5):
                        choice = planner.choose(state)
                        self.assertIsInstance(choice.skill, DepartOceanSpawn)
                        self.assertFalse(choice.skill.step(ex, state))
                        choice.skill.abort()  # The round stops before post-action validation.
                        world.tick += gap
                        state.set_status(world.status())
                    choice = planner.choose(state)
                    if gap:
                        self.assertIsInstance(choice.skill, DepartOceanSpawn)
                        self.assertIsNone(planner.environment_block(DepartOceanSpawn.goal))
                    else:
                        self.assertEqual(choice.skill.name, "gather_wood")
                        self.assertIsNotNone(planner.environment_block(DepartOceanSpawn.goal))
                        self.assertEqual(planner.choose(state).skill.name, "gather_wood")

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

    def test_departure_bypasses_wreck_mast_and_lands_on_wooded_shore(self):
        world = Ocean({(74, 65, 0): "oak_log"}, beach=True,
                      mast=[(0, y, -40) for y in range(57, 67)])
        choice, ex, state, _ = self.choose(world)
        drive(choice.skill, ex, state, max_steps=8)
        # The closer mast is not a landfall, even when rescanning mid-voyage.
        self.assertGreater(world.calls[0][1]["x"], 15)
        self.assertGreaterEqual(state.pos[0], 65)
        self.assertTrue(state.st["on_ground"])
        self.assertFalse(state.st["in_water"])

    def test_section_fallback_does_not_reselect_a_mast_but_respects_nearby_land(self):
        for shore in (False, True):
            with self.subTest(shore=shore):
                world = Ocean(mast=[(112, y, 0) for y in range(57, 67)],
                              sand_height=lambda x, z: 63 if shore and (x, z) == (113, 0) else 0)
                world.trees.clear()  # Only the section probe sees this mast.
                _, state = world.session()
                cue, _ = ocean_departure._cues(world, world.view, state.st, state.pos, set(), sections=True)
                self.assertEqual(cue, (112, 63, 0) if shore else None)

    def test_unloaded_sections_do_not_prove_ocean(self):
        world = Ocean()
        with patch.object(world, "get_section", side_effect=ApiError("not_loaded", "missing")):
            choice, _, _, _ = self.choose(world)
        self.assertNotEqual(choice.skill.name, DepartOceanSpawn.name)

    def test_worker_can_validate_without_live_terrain_and_run_still_rechecks(self):
        world = Ocean(land=True)
        ex, state = world.session()
        snap = clone_state_for_worker(state)
        self.assertIsNone(snap.terrain_view)
        choice, errors, _ = resolve_choice(
            {"skill": DepartOceanSpawn.name, "args": {}}, snap, REGISTRY, "offline",
        )
        self.assertFalse(errors)
        self.assertEqual(choice.name, DepartOceanSpawn.name)
        self.assertFalse(world.sections)
        with self.assertRaisesRegex(Replan, "未观测到无林海上落脚点"):
            drive(choice, ex, state)
        self.assertFalse(world.calls)

    def test_seafloor_dirt_does_not_veto_or_steer_departure(self):
        world = Ocean({(-16, 40, -12): "dirt", (8, 45, -16): "dirt"})
        choice, ex, state, _ = self.choose(world, exhausted=True)
        self.assertEqual(choice.skill.name, DepartOceanSpawn.name)
        choice.skill.step(ex, state)
        self.assertAlmostEqual(state.pos[0], 0.5)
        self.assertLess(state.pos[2], -20)
        choice.skill.abort()

    def test_forest_then_grass_then_sand_choose_the_nearest_within_each_tier(self):
        world = Ocean({(20, 63, 0): "sand", (30, 63, 0): "sand",
                       (-40, 63, 0): "grass_block", (80, 63, 0): "dirt",
                       (90, 71, 0): "oak_log", (0, 73, 93): "oak_leaves"})
        _, state = world.session()
        for expected, remove in (
            ((90, 71, 0), ((90, 71, 0),)),
            ((0, 73, 93), ((0, 73, 93),)),
            ((-40, 63, 0), ((-40, 63, 0), (80, 63, 0))),
            ((30, 63, 0), ()),
        ):
            with self.subTest(expected=expected):
                cue, _ = ocean_departure._cues(world, world.view, state.st, state.pos, set(), sections=False)
                self.assertEqual(cue, expected)
                for cell in remove:
                    del world.trees[cell]

    def test_near_sand_alone_does_not_turn_departure(self):
        world = Ocean({(15, 63, 0): "sand"})
        _, state = world.session()
        cue, _ = ocean_departure._cues(world, world.view, state.st, state.pos, set(), sections=True)
        self.assertIsNone(cue)

    def test_blocked_lead_turns_back_into_open_water_and_stays_on_new_heading(self):
        world = Ocean({(30, 63, 0): "sand"}, islet_radius=-1,
                      sand_height=lambda x, z: 68 if x >= 2 or (x >= 0 and abs(z) >= 2) else 0)
        world.st.update(pos=[0.5, 62.8, 0.5], in_water=True, on_ground=False)
        ex, state = world.session()
        ocean_departure._search(state).departed = True
        with patch.object(ocean_departure, "time", SimpleNamespace(
            monotonic=lambda: 360.0 if len(world.calls) >= 4 else 0.0,
        )):
            with self.assertRaisesRegex(Replan, "360 秒"):
                drive(DepartOceanSpawn(), ex, state)
        first, keys = world.calls[0]
        self.assertEqual(first, "control")
        self.assertGreater(math.sin(keys["yaw"]), 0)  # Retreat west, away from the eastward lead.
        self.assertLess(state.pos[0], -30)  # Still heading away after the 24 m cue rescan.

    def test_departed_bot_can_leave_a_wide_woodless_sandbar_at_night(self):
        world = Ocean({(0, 63, 20): "sand"}, sand_height=lambda x, z: 63 if x >= -4 and z >= -4 else 0)
        world.st.update(time_of_day=18000)
        self.assertNotEqual(self.choose(world)[0].skill.name, DepartOceanSpawn.name)
        ex, state = world.session()
        ocean_departure._search(state).departed = True
        self.assertEqual(DepartOceanSpawn.confirmed_block(state), "")
        with patch.object(ocean_departure, "time", SimpleNamespace(
            monotonic=lambda: 360.0 if len(world.calls) >= 3 else 0.0,
        )):
            with self.assertRaisesRegex(Replan, "360 秒"):
                drive(DepartOceanSpawn(), ex, state)
        self.assertTrue(state.st["in_water"])
        self.assertLess(state.pos[2], -50)  # Continue north even when the sandbar is the only distant cue.

    def test_sandbar_resume_still_requires_two_open_directions_and_no_logs_within_64(self):
        for world in (
            Ocean(sand_height=lambda x, z: 63 if x >= -4 or abs(z) > 2 else 0),
            Ocean({(50, 65, 0): "oak_log"}, sand_height=lambda x, z: 63 if x >= -4 and z >= -4 else 0),
        ):
            with self.subTest(logs=world.trees):
                _, state = world.session()
                ocean_departure._search(state).departed = True
                self.assertNotEqual(DepartOceanSpawn.confirmed_block(state), "")

    def test_nearby_grass_is_a_heading_not_a_veto_by_day_or_night(self):
        for tod in (3000, 18000):
            with self.subTest(tod=tod):
                world = Ocean({(48, 63, 0): "grass_block", (-12, 40, 0): "dirt"}, islet_radius=0)
                world.st.update(time_of_day=tod)
                choice, ex, state, _ = self.choose(world, exhausted=True)
                self.assertEqual(choice.skill.name, DepartOceanSpawn.name)
                choice.skill.step(ex, state)
                self.assertGreater(state.pos[0], 20)
                self.assertAlmostEqual(state.pos[2], 0.5)
                choice.skill.abort()

    def test_night_fall_is_routed_to_departure_without_a_prior_dry_probe(self):
        world = Ocean({(48, 63, 0): "grass_block"})
        world.st.update(pos=[2.5, 62.8, 0.5], time_of_day=18000, in_water=True, on_ground=False)
        choice, ex, state, _ = self.choose(world)
        self.assertEqual(choice.skill.name, DepartOceanSpawn.name)
        choice.skill.step(ex, state)
        self.assertGreater(state.pos[0], 20)
        choice.skill.abort()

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

    def test_close_drowned_blocks_toward_but_not_away_or_across(self):
        pos = (0.5, 62.8, 0.5)
        threats = [(4.0, 61, 0.5)]
        for (dx, dz), allowed in (((1, 0), False), ((-1, 0), True), ((0, -1), True), ((0, 1), True)):
            with self.subTest(direction=(dx, dz)):
                self.assertEqual(ocean_departure._avoid_drowned(dx, dz, pos, threats, 24), allowed)

    def test_blind_departure_can_swim_across_a_close_drowned(self):
        world = Ocean(islet_radius=-1)
        world.st.update(pos=[0.5, 62.8, 0.5], in_water=True, on_ground=False)
        world.drowned = [(0.5, 61, -3.0)]
        ex, state = world.session()
        ocean_departure._search(state).departed = True
        with patch.object(ocean_departure, "time", SimpleNamespace(
            monotonic=lambda: 360.0 if world.calls else 0.0,
        )):
            with self.assertRaisesRegex(Replan, "360 秒"):
                drive(DepartOceanSpawn(), ex, state)
        self.assertGreater(abs(state.pos[0] - 0.5), 20)
        self.assertAlmostEqual(state.pos[2], 0.5)

    def test_first_ocean_hit_sprints_away_and_delays_pathfinding(self):
        world = HitOcean()
        ex, state = world.session()
        drive(DepartOceanSpawn(), ex, state)

        name, keys = world.calls[1]
        self.assertEqual(name, "control")
        self.assertTrue(keys["forward"] and keys["jump"] and keys["sprint"])
        self.assertEqual(keys["ms"], 1200)
        self.assertIn("hurt", keys["stop_on"])
        x0, _, z0 = world.action_starts[1]
        x1, _, z1 = world.action_starts[2]
        self.assertLess(x1, x0)  # Away from the fresh skeleton, not toward the log cue.
        self.assertGreater(abs(z1 - z0), 1.0)  # Prefer a lateral escape to a 180° retreat.

        path_retry = next(i for i, (op, _) in enumerate(world.calls) if i >= 2 and op == "move_to")
        traveled = sum(math.dist(a[::2], b[::2]) for a, b in
                       zip(world.action_starts[1:path_retry], world.action_starts[2:path_retry + 1]))
        self.assertGreaterEqual(traveled + 1e-9, 16)
        self.assertLess(traveled, 18.001)
        self.assertTrue(state.st["on_ground"])
        self.assertGreaterEqual(state.pos[0], 65)

    def test_low_health_or_second_ocean_hit_hands_off_the_hurt(self):
        for hp, hit_again, expected_ops in ((5, False, ["move_to"]), (14, True, ["move_to", "control"])):
            with self.subTest(hp=hp, hit_again=hit_again):
                world = HitOcean(hp=hp, hit_again=hit_again)
                ex, state = world.session()
                with self.assertRaises(Replan) as failure_info:
                    drive(DepartOceanSpawn(), ex, state)
                self.assertEqual([name for name, _ in world.calls], expected_ops)
                code, extra = failure(failure_info.exception)
                self.assertEqual(code, "interrupted")
                self.assertEqual(extra.get("cause", extra.get("interrupted_by")), "hurt")

    def test_ocean_hit_does_not_sprint_through_a_blocked_water_lane(self):
        world = HitOcean()
        world.sand_height = lambda x, z: 63 if x == 9 or not -1 <= z <= 1 else 0
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "没有已观测的开阔水面退路"):
            drive(DepartOceanSpawn(), ex, state)
        self.assertEqual([name for name, _ in world.calls], ["move_to"])

    def test_ocean_hit_does_not_sprint_after_safety_takes_over(self):
        for takeover in ("epoch", "safe_mode", "critical_hp"):
            with self.subTest(takeover=takeover):
                world = HitOcean()
                ex, state = world.session()
                query = world.get_entities

                def observe(**args):
                    if world.calls:
                        if takeover == "epoch":
                            ex._preempt_epoch += 1
                        elif takeover == "safe_mode":
                            state.safe_mode_until = time.monotonic() + 60
                        else:
                            world.st["health"] = 6
                            state.set_status(world.status())
                    return query(**args)

                with patch.object(world, "get_entities", side_effect=observe), self.assertRaises(Replan):
                    drive(DepartOceanSpawn(), ex, state)
                self.assertEqual([name for name, _ in world.calls], ["move_to"])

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

    def test_near_tree_across_water_is_a_destination(self):
        choice, ex, state, _ = self.choose(Ocean({(17, 64, 0): "oak_log"}))
        self.assertEqual(choice.skill.name, DepartOceanSpawn.name)
        choice.skill.step(ex, state)
        self.assertGreater(state.pos[0], 15)
        choice.skill.abort()

    def test_urgent_drowning_still_preempts_planned_night_swim(self):
        world = Ocean()
        choice, ex, state, planner = self.choose(world)
        choice.skill.step(ex, state)
        choice.skill.abort()
        world.st.update(time_of_day=18000, submerged=True, oxygen=4)
        state.set_status(world.status())
        self.assertEqual(planner.choose(state).skill.name, "emergency_escape")

    def test_drowning_under_the_platform_swims_clear_before_surfacing(self):
        world = Ocean()
        world.stall = True  # The emergency shore search cannot land on the platform.
        world.st.update(pos=[0.5, 60.4, 0.5], time_of_day=18000, in_water=True,
                        submerged=True, on_ground=False, oxygen=4)
        choice, ex, state, planner = self.choose(world)
        self.assertEqual(choice.skill.name, "emergency_escape")
        self.assertEqual(choice.skill.args["intent"], "surface")

        def control(**keys):
            world.calls.append(("control", keys))
            x, y, z = world.st["pos"]
            if keys.get("forward"):
                if world.st["submerged"]:
                    self.assertFalse(keys.get("jump"))
                else:
                    self.assertTrue(keys.get("jump"))
                yaw = keys["yaw"]
                world.st.update(pos=[x - 1.0 * math.sin(yaw), y, z - 1.0 * math.cos(yaw)])
            elif world.st["submerged"]:
                self.assertTrue(keys["jump"])
                self.assertTrue(x < -1.35 or x > 2.35 or z < -1.35 or z > 2.35)
                world.st.update(pos=[x, 62.8, z], submerged=False, oxygen=20)
            return {"pos": world.st["pos"]}

        with patch.object(world, "control", side_effect=control), patch.object(
            world, "get_block", side_effect=lambda pos, **_: {"name": world.view.name(tuple(pos))},
        ):
            with self.assertRaisesRegex(Replan, "登岸未完成"):
                drive(choice.skill, ex, state)
        self.assertFalse(state.st["submerged"])
        self.assertTrue(state.st["in_water"])
        self.assertTrue(any(name == "move_to" or (keys.get("forward") and keys.get("jump"))
                            for name, keys in world.calls))
        state.last_hurt_at = time.monotonic()
        state.last_hurt_info = {"source": "minecraft:drown"}
        self.assertEqual(planner.choose(state).skill.name, DepartOceanSpawn.name)

    def test_campaign_dispatches_ocean_departure_before_attempting_prep_wood(self):
        world = Ocean()
        _, state = world.session()
        planner = CampaignPlanner(strategy="rule")
        planner.rules.station_client = world
        self.assertEqual(planner.select(state, []).skill.name, DepartOceanSpawn.name)

    def test_campaign_pre_mine_provision_gates_depart_before_scouting_or_wood(self):
        for hp, ordinary in ((13, "scout_island"), (20, "gather_wood")):
            for islet in (True, False):
                with self.subTest(hp=hp, islet=islet):
                    world = Ocean({(13, 48, -6): "coal_ore"}, islet_top=64, land=not islet)
                    world.items.update(birch_log=4, stone_pickaxe=1, stone_axe=1, stone_sword=1)
                    world.st.update(health=hp, food=18)
                    _, state = world.session()
                    planner = CampaignPlanner(
                        strategy="rule", ledger=(replace(GOAL_MAP["smelt_iron"], prereq_goals=()),),
                        mine_surface_observer=lambda _: True,
                    )
                    planner.rules.station_client = world
                    planner.record_environment_block(REGISTRY["gather_food"](), EnvBlocked(
                        "无动物", missing_predicate="food_source", searched_volume="nearby", wake_on="chunk_moved",
                    ), state)
                    choice = planner.select(state, [])
                    self.assertIsNotNone(choice.skill, choice.reason)
                    self.assertEqual(choice.skill.name, DepartOceanSpawn.name if islet else ordinary, choice.reason)
