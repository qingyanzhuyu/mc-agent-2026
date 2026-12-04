"""阶段一回归单测：地下矿道就地工作台/沿主矿井返程、森林丘陵避难所选址与轻量整平、--stop-on-death。"""
from __future__ import annotations

import math
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.__main__ import build_parser
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.loop.starter_skills import CraftGear, GatherWood, ScoutIsland, reset_world_memo
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills.base import Skill
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron_gear import CraftIronGear
from mcagent.skills.items import bare
from mcagent.skills.mine_return import (
    _climb_out_stairs,
    _has_solid_mine_ceiling,
    is_underground_in_mine,
    record_mine_trail,
    return_to_surface_from_mine,
)
from mcagent.skills.recipes import craft_recipe
from mcagent.skills.shelter_site import evaluate_shelter_site, select_shelter_center
from mcagent.skills.spawn_shelter import BuildSpawnShelter, _site_is_valid
from mcagent.skills.surface_return import ReturnToSurface, observe_surface_return
from mcagent.skills.survival_food import GatherFood, has_ready_food_lease
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from tests.test_spawn_shelter import prefetch_grid
from tests.test_sprint15_shelter_and_fixes import _Sprint15World


def _sealed_room():
    blocks = {(x, y, z): "dirt" for x in range(-2, 3) for z in range(-2, 3) for y in range(63, 67)}
    del blocks[0, 64, 0], blocks[0, 65, 0]
    return blocks


def _sealed_session(world, **info):
    world.st.update(time_of_day=18000, is_day=False)
    ex, state = world.session()
    state.set_sealed_shelter({"pos": [0, 64, 0], "cap": [0, 66, 0], "dim": "overworld", **info})
    return ex, state


class _MineWorld(GridWorld):
    """支持地下矿道、地表树/营地工作台、就地合成与路径约束的离线夹具。"""

    def __init__(self, *, pos=(0.5, 34.0, 0.5), blocks=None, items=None, fail_surface_direct_from_y=50.0, block_shaft_nav=False):
        super().__init__(pos=list(pos), blocks=blocks or {}, items=items or {})
        self.st.update(dimension="overworld", ready=True, alive=True, on_ground=True, health=20.0, food=20.0)
        self.fail_surface_direct_from_y = fail_surface_direct_from_y
        self.block_shaft_nav = block_shaft_nav
        self.move_targets: list[list[float]] = []

    def find_blocks(self, types=None, radius=32, limit=32, **kwargs):
        wanted = {bare(t) for t in (types or [])}
        px, py, pz = self.st["pos"]
        hits = []
        for (bx, by, bz), name in self.blocks.items():
            bname = bare(name)
            if wanted and bname not in wanted:
                continue
            d = math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5))
            if d <= float(radius):
                hits.append({"name": bname, "pos": [bx, by, bz], "distance": round(d, 2)})
        hits.sort(key=lambda h: h["distance"])
        return {"blocks": hits[: int(limit)]}

    def get_entities(self, radius=32, types=None):
        mob = self.st.get("nearest_hostile")
        return {"entities": [mob] if mob and mob["dist"] <= radius and (not types or mob["name"] in types) else []}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        dest = list(pos) if pos is not None else [x, y, z]
        self.move_targets.append(list(dest))
        cur = list(self.st["pos"])
        if self.block_shaft_nav and float(dest[1]) > float(cur[1]) + 2.0:
            raise ApiError("path_not_found", "shaft blocked")
        # 模拟地下直接寻路地表树/箱子失败，但沿主矿井分段上升（单步 dy<=14）成功
        if (
            self.fail_surface_direct_from_y is not None
            and float(cur[1]) < self.fail_surface_direct_from_y
            and float(dest[1]) >= self.fail_surface_direct_from_y
            and (float(dest[1]) - float(cur[1])) > 16.0
        ):
            raise ApiError("path_not_found", "cannot path directly from deep mine to surface")
        self.st["pos"] = [float(dest[0]), float(dest[1]), float(dest[2])]
        self.calls.append(("move_to", {"pos": dest, "rng": rng}))
        return {"pos": list(self.st["pos"])}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        if item.endswith("_planks"):
            log = item.removesuffix("_planks") + "_log"
            self.items[log] -= 1
            self.items[item] = self.items.get(item, 0) + 4
            return {"crafted": item}
        if item == "crafting_table":
            for k in list(self.items):
                if k.endswith("_planks") and self.items[k] >= 4:
                    self.items[k] -= 4
                    break
            self.items["crafting_table"] = self.items.get("crafting_table", 0) + 1
            return {"crafted": "crafting_table"}
        if item == "stick":
            for k in list(self.items):
                if k.endswith("_planks") and self.items[k] >= 2:
                    self.items[k] -= 2
                    break
            self.items["stick"] = self.items.get("stick", 0) + 4
            return {"crafted": "stick"}
        if item == "iron_pickaxe":
            self.items["iron_ingot"] -= 3
            self.items["stick"] -= 2
            self.items["iron_pickaxe"] = self.items.get("iron_pickaxe", 0) + 1
            return {"crafted": "iron_pickaxe"}
        if item == "stone_pickaxe":
            self.items["cobblestone"] -= 3
            self.items["stick"] -= 2
            self.items["stone_pickaxe"] = self.items.get("stone_pickaxe", 0) + 1
            return {"crafted": "stone_pickaxe"}
        return super().craft(item, count, stop_on=stop_on)

    def place(self, item, pos=None, *, stop_on=None):
        if pos is None:
            px, py, pz = map(math.floor, self.st["pos"])
            pos = [px + 1, py, pz]
        res = super().place(item, pos, stop_on=stop_on)
        return {**res, "pos": list(pos)}


class _TableRouteWorld(_MineWorld):
    def __init__(self, tables, approach, *, blocks=None):
        super().__init__(pos=(0.5, 64, 0.5), blocks={**(blocks or {}), **dict.fromkeys(tables, "crafting_table")},
                         items={"iron_ingot": 4, "stick": 2})
        self.approach = approach

    def find_blocks(self, types=None, radius=32, limit=32, **kwargs):
        self.calls.append(("find_blocks", {"types": types, "radius": radius}))
        return super().find_blocks(types, radius, limit, **kwargs)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        self.move_targets.append(list(pos))
        self.st["pos"] = list(self.approach(tuple(pos), self.st["pos"]))
        return {"pos": self.st["pos"]}


class IronTableRouteTests(unittest.TestCase):
    def test_observed_and_recorded_table_share_cooldown_across_targets(self):
        table = (6, 64, 0)
        for code in ("path_not_found", "stalled"):
            with self.subTest(code=code):
                def approach(_, start):
                    if start[0] < 6:
                        raise ApiError(code, "blocked approach")
                    return (7.5, 64, 0.5)

                world = _TableRouteWorld([table], approach)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_station("crafting_table", table)
                with self.assertRaises(EnvBlocked):
                    drive(CraftIronGear(item="iron_pickaxe"), ex, state)

                world.st["pos"] = [-0.5, 64, 0.5]  # nearby, but not the same foot cell
                with self.assertRaises(EnvBlocked):
                    drive(CraftIronGear(item="iron_boots"), ex, state)
                self.assertEqual(world.move_targets, [list(table)])
                self.assertIn(table, memo.stations("crafting_table"))

                world.st["pos"] = [12.5, 64, 0.5]  # approach from the other side
                drive(CraftIronGear(item="iron_pickaxe"), ex, state)
                self.assertEqual(world.move_targets, [list(table)] * 2)
                self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_station_cooldown_expires_and_is_scoped_to_the_world(self):
        table = (20, 64, 0)

        def blocked(*_):
            raise ApiError("path_not_found", "blocked approach")

        world = _TableRouteWorld([table], blocked)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table)
        with patch("mcagent.skills.mine_return.monotonic", return_value=1000.0) as clock:
            for now in (1000.0, 1119.0, 1120.0):
                clock.return_value = now
                with self.assertRaises(EnvBlocked):
                    drive(CraftIronGear(item="iron_pickaxe"), ex, state)
            self.assertEqual(world.move_targets, [list(table)] * 2)

            world.st["dimension"] = "the_nether"
            memo_for(state).record_station("crafting_table", table, dimension="the_nether")
            with self.assertRaises(EnvBlocked):
                drive(CraftIronGear(item="iron_pickaxe"), ex, state)
            self.assertEqual(world.move_targets, [list(table)] * 3)

    def test_arrival_behind_wall_does_not_confirm_station_or_repeat_route(self):
        table = (20, 64, 0)
        wall = {(19, y, z): "stone" for y in (64, 65) for z in (-1, 0, 1)}
        world = _TableRouteWorld([table], lambda *_: (17.5, 64, 0.5), blocks=wall)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station("crafting_table", table)
        for item in ("iron_pickaxe", "iron_boots"):
            with self.assertRaises(EnvBlocked):
                drive(CraftIronGear(item=item), ex, state)
        self.assertEqual(world.move_targets, [list(table)])
        self.assertNotIn("craft", ex.acts)
        self.assertIn(table, memo.stations("crafting_table"))

    def test_recorded_table_handoff_crafts_at_the_verified_station(self):
        table = (20, 64, 0)
        world = _TableRouteWorld([table], lambda *_: (18.5, 64, 0.5))
        ex, state = world.session()
        memo_for(state).set_camp([20, 64, 1], crafting_table=table)
        steps = drive(CraftIronGear(item="iron_pickaxe"), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "craft"])
        self.assertEqual(world.move_targets, [list(table)])
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_iron_reinforcement_retains_reserve_and_rechecks_safety_before_equip(self):
        class ReinforcementWorld(_MineWorld):
            def __init__(self):
                super().__init__(pos=(0.5, 64, 0.5),
                                 blocks={(0, 63, 0): "stone", (1, 63, 0): "stone"},
                                 items={"crafting_table": 1, "iron_ingot": 11})
                self.st.update(is_day=True, time_of_day=1000)
                self.armor = {}

            def inventory(self, timeout=10):
                return {**super().inventory(timeout), "armor": self.armor.copy()}

            def craft(self, item, count=1, *, stop_on=None):
                self.calls.append(("craft", {"item": item, "count": count}))
                assert (item, count) == ("iron_chestplate", 1)
                assert "crafting_table" in self.blocks.values()
                self.items["iron_ingot"] -= 8
                self.items[item] = 1
                return {"crafted": item, "gained": 1}

            def equip(self, item, slot="hand", *, stop_on=None):
                receipt = super().equip(item, slot, stop_on=stop_on)
                assert slot == "torso"
                self.items[item] -= 1
                self.armor["chest"] = {"name": item, "count": 1}
                return receipt

        for change in ("reserve_lost", "hostile_after_craft", "none"):
            with self.subTest(change=change):
                world = ReinforcementWorld()
                ex, state = world.session()
                skill = CraftIronGear(item="iron_chestplate", reinforce=True)
                self.assertFalse(skill.step(ex, state))  # Place.
                if change == "reserve_lost":
                    world.items["iron_ingot"] = 10
                    with self.assertRaisesRegex(Replan, "铁料预算"):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["place", "dig"])
                    self.assertEqual(state.count("iron_ingot"), 10)
                    self.assertEqual(state.count("iron_chestplate"), 0)
                elif change == "hostile_after_craft":
                    self.assertFalse(skill.step(ex, state))  # Craft.
                    world.st["nearest_hostile"] = {"name": "zombie", "dist": 8}
                    with self.assertRaises(Replan):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["place", "craft"])
                    self.assertFalse(world.armor)
                    self.assertEqual(state.count("iron_ingot"), 3)
                else:
                    drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["place", "craft", "dig", "equip"])
                    self.assertEqual(state.count("iron_ingot"), 3)
                    self.assertEqual(world.armor["chest"]["name"], "iron_chestplate")
                    self.assertEqual(state.count("crafting_table"), 1)


class _HillyShelterWorld(GridWorld):
    def __init__(self, *, pos=(0.5, 64.0, 0.5), blocks=None, items=None):
        super().__init__(pos=list(pos), blocks=blocks or {}, items=items or {})
        self.st.update(dimension="overworld", ready=True, alive=True, on_ground=True, health=20.0, food=20.0)
        self.dug_cells: list[tuple[int, int, int]] = []
        self.placed_cells: list[tuple[tuple[int, int, int], str]] = []
        self.block_reads: list[tuple[int, int, int]] = []

    def get_block(self, pos):
        self.block_reads.append(tuple(pos))
        return super().get_block(pos)

    def dig(self, pos, collect=True, *, stop_on=None):
        cell = (int(pos[0]), int(pos[1]), int(pos[2]))
        self.dug_cells.append(cell)
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def place(self, item, pos=None, *, stop_on=None):
        cell = (int(pos[0]), int(pos[1]), int(pos[2]))
        self.placed_cells.append((cell, bare(item)))
        return super().place(item, pos, stop_on=stop_on)


class Phase1MineReturnShelterDeathTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        reset_all_world_memos()
        reset_all_voxel_caches()

    def tearDown(self) -> None:
        reset_world_memo()
        reset_all_world_memos()
        reset_all_voxel_caches()

    def test_craft_iron_gear_underground_crafts_temp_table_in_place_when_wood_available(self) -> None:
        blocks = {(x, 33, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        blocks[(0, 36, 0)] = "stone"
        world = _MineWorld(
            pos=(0.5, 34.0, 0.5),
            blocks=blocks,
            items={"iron_ingot": 3, "stick": 2, "oak_log": 2},
        )
        world.passive_dig_drops = frozenset({"crafting_table"})
        ex, state = world.session()
        memo_for(state).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=34, lowest_pos=[0, 34, 0])
        self.assertTrue(is_underground_in_mine(ex, state))

        steps = drive(CraftIronGear(item="iron_pickaxe"), ex, state)
        self.assertEqual(world.items.get("iron_pickaxe", 0), 1)
        self.assertTrue(any(s.get("op") == "place" and s.get("item") == "crafting_table" for s in steps))
        self.assertEqual(world.items.get("crafting_table"), 1)
        self.assertFalse(memo_for(state).has_station("crafting_table", dimension="overworld"))
        # 就地合成放台，无需回地表
        self.assertLess(float(world.st["pos"][1]), 40.0)

    def test_sealed_iron_gear_checks_and_reuses_recorded_table_without_roaming(self) -> None:
        local, outside = (1, 64, 0), (2, 67, 0)
        blocks = _sealed_room()
        blocks[outside] = "crafting_table"
        world = _MineWorld(pos=(0.5, 64, 0.5), blocks=blocks, items={"iron_ingot": 3, "stick": 2})
        ex, state = _sealed_session(world)
        skill = CraftIronGear(item="iron_pickaxe")
        self.assertFalse(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(craft_recipe(ex, state, "iron_pickaxe"), ex, state)
        self.assertEqual(ex.acts, [])

        world.blocks[local] = "crafting_table"

        state.set_sealed_shelter({**state.get_sealed_shelter(), "work_stations": {"crafting_table": local}})
        world.st["nearest_hostile"] = {"name": "creeper", "dist": 2}
        state.set_status(world.status())
        self.assertFalse(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "避难所当前不适合"):
            drive(CraftIronGear(item="iron_pickaxe"), ex, state)
        self.assertEqual(ex.acts, [])
        del world.st["nearest_hostile"]
        state.set_status(world.status())
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)
        self.assertIn("craft", [step["op"] for step in steps])
        self.assertEqual(skill.verify_done(state, {}), "")
        self.assertEqual(world.move_targets, [])
        self.assertEqual(world.blocks[0, 66, 0], "dirt")

    def test_sealed_food_loads_then_collects_only_local_lease(self) -> None:
        local, outside = (1, 64, 0), (2, 67, 0)
        blocks = _sealed_room()
        blocks[local] = blocks[outside] = "furnace"
        world = _Sprint15World(blocks=blocks, items={"beef": 2, "coal": 1})
        ex, state = _sealed_session(world, work_stations={"furnace": local})
        book = lease_book_for(state)
        remote = book.register_lease(
            outside, dimension="overworld", station_kind="furnace",
            input_item="beef", expected_output="cooked_beef", count=1, consumer="gather_food",
        )
        remote.ready_at = 0
        self.assertFalse(has_ready_food_lease(state))
        cook = GatherFood(cook=True, hunt=False, target_restore=32)
        self.assertTrue(cook.can_start(state))
        drive(cook, ex, state)
        self.assertEqual(world.furnace_in[local], {"beef": 2})
        self.assertEqual(state.count("cooked_beef"), 0)
        self.assertEqual(cook.verify_done(state), "")
        self.assertFalse(has_ready_food_lease(state))

        world.furnace_in[local].clear()
        world.furnace_out[local] = {"cooked_beef": 2}
        lease = book.get_lease(local)
        self.assertIsNotNone(lease)
        lease.ready_at = 0
        self.assertTrue(has_ready_food_lease(state))
        pickup = GatherFood(cook=True, hunt=False, target_restore=32)
        self.assertTrue(pickup.can_start(state))
        drive(pickup, ex, state)
        self.assertEqual(state.count("cooked_beef"), 2)
        self.assertEqual(pickup.verify_done(state), "")
        self.assertIs(book.get_lease(outside), remote)
        self.assertTrue(all(tuple(args["target"]["pos"]) == local
                            for op, args in world.calls if op in ("window_view", "window_act")))
        self.assertEqual(world.move_kwargs, [])
        self.assertEqual(world.blocks[0, 66, 0], "dirt")

    def test_sealed_food_drops_stale_local_lease_without_roaming(self) -> None:
        local = (1, 64, 0)
        world = _Sprint15World(blocks=_sealed_room(), is_day=False)
        ex, state = _sealed_session(world, work_stations={"furnace": local})
        book = lease_book_for(state)
        book.register_lease(local, input_item="beef", count=1, ready_at=0, consumer="gather_food")
        skill = GatherFood(cook=True, hunt=False)
        self.assertTrue(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertIsNone(book.get_lease(local))
        self.assertFalse(has_ready_food_lease(state))
        self.assertEqual(world.move_kwargs, [])

    def test_craft_iron_gear_underground_returns_along_shaft_to_camp_table_when_no_wood(self) -> None:
        blocks = {
            (0, 33, 0): "stone",
            (0, 36, 0): "stone",
            (2, 64, 0): "crafting_table",
            (2, 63, 0): "grass_block",
        }
        world = _MineWorld(
            pos=(0.5, 34.0, 0.5),
            blocks=blocks,
            items={"iron_ingot": 3, "stick": 2},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=34, lowest_pos=[0, 34, 0])
        memo.set_camp([0, 64, 0], dimension="overworld", crafting_table=[2, 64, 0])

        steps = drive(CraftIronGear(item="iron_pickaxe"), ex, state)
        self.assertEqual(world.items.get("iron_pickaxe", 0), 1)
        self.assertGreaterEqual(float(world.st["pos"][1]), 62.0)
        self.assertTrue(any(s.get("reason") == "return_primary_mine_shaft" for s in steps))

    def test_craft_iron_gear_places_portable_table_after_return_from_tight_mine(self) -> None:
        blocks = {(x, y, z): "stone" for x in range(-4, 5) for z in range(-4, 5) for y in range(30, 40)}
        del blocks[0, 34, 0], blocks[0, 35, 0]
        blocks.update({(x, 63, z): "grass_block" for x in range(-2, 3) for z in range(-2, 3)})
        world = _MineWorld(
            blocks=blocks, items={"iron_ingot": 3, "stick": 2, "crafting_table": 1},
        )
        world.passive_dig_drops = frozenset({"crafting_table"})
        ex, state = world.session()
        memo_for(state).set_mine_shaft([0, 64, 0], lowest_y=34, lowest_pos=[0, 34, 0])

        steps = drive(CraftIronGear(item="iron_pickaxe"), ex, state)

        placement, = [s for s in steps if s["op"] == "place" and s["item"] == "crafting_table"]
        self.assertGreaterEqual(placement["pos"][1], 64)
        self.assertTrue(any(s.get("reason") == "return_primary_mine_shaft" for s in steps))
        self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_gather_wood_underground_returns_via_shaft_before_chopping_surface_logs(self) -> None:
        blocks = {
            (0, 33, 0): "stone",
            (0, 36, 0): "stone",
            (4, 64, 0): "oak_log",
            (4, 65, 0): "oak_log",
            (4, 63, 0): "grass_block",
        }
        world = _MineWorld(pos=(0.5, 34.0, 0.5), blocks=blocks, items={})
        ex, state = world.session()
        memo_for(state).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=34, lowest_pos=[0, 34, 0])

        steps = drive(GatherWood(count=1), ex, state)
        self.assertGreaterEqual(world.items.get("oak_log", 0), 1)
        self.assertFalse(any(s.get("error_code") == "path_not_found" for s in steps))
        self.assertTrue(any(s.get("reason") == "return_primary_mine_shaft" for s in steps))

    def test_gather_wood_underground_fails_fast_without_poisoning_surface_wood_memo(self) -> None:
        blocks = {
            (0, 33, 0): "stone",
            (0, 36, 0): "stone",
            (0, 63, 0): "grass_block",
            (4, 64, 0): "oak_log",
            (4, 63, 0): "grass_block",
        }
        world = _MineWorld(pos=(0.5, 34.0, 0.5), blocks=blocks, items={}, block_shaft_nav=True)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=34, lowest_pos=[0, 34, 0])

        planner = RulePlanner(ledger=(), registry={cls.name: cls for cls in (GatherWood, ScoutIsland, ReturnToSurface)})
        self.assertIsInstance(planner.choose(state).skill, ReturnToSurface)
        # An explicitly invoked wood task can still report the obstructed exit.
        wood = GatherWood(count=3)
        with self.assertRaisesRegex(EnvBlocked, "地下矿道") as blocked:
            drive(wood, ex, state)
        planner.record_environment_block(wood, blocked.exception, state)
        recovery = planner.choose(state).skill
        self.assertIsInstance(recovery, ReturnToSurface)
        with self.assertRaises(EnvBlocked) as held:
            drive(recovery, ex, state)
        planner.record_environment_block(recovery, held.exception, state)
        self.assertTrue(planner.choose(state).mine_recovery)
        self.assertIsNone(planner.make_relocate_skill(state))

        # A one-cell rise under the old roof cannot release the gate.
        world.st["pos"][1] += 1
        state.set_status(world.status())
        observe_surface_return(ex, state)
        self.assertTrue(planner.choose(state).mine_recovery)
        self.assertIsNone(planner.environment_block(wood.goal))
        world.st["pos"] = [0.5, 64.0, 0.5]
        state.set_status(world.status())
        observe_surface_return(ex, state)
        self.assertIsInstance(planner.choose(state).skill, GatherWood)
        # 地表原木不得因在地下盲搜而被拉黑
        self.assertFalse(memo.is_blocked((4, 64, 0), dimension="overworld", category="wood"))

    def test_gather_wood_tries_another_safe_step_after_local_climb_failure(self) -> None:
        class StuckStepWorld(_MineWorld):
            def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
                if pos == [1.5, 70.0, 0.5]:
                    raise ApiError("stalled", "first stair won't move")
                return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)

            def place(self, item, pos=None, *, stop_on=None):
                if pos == [1, 69, 0]:
                    raise ApiError("place_failed", "first stair support was refused")
                return super().place(item, pos, stop_on=stop_on)

        for failure_code in ("stalled", "place_failed"):
            with self.subTest(code=failure_code):
                blocks = {
                    (0, 68, 0): "stone",
                    (0, 72, 0): "stone",
                    (-1, 69, 0): "stone",
                    (-1, 70, 0): "dirt",
                    (-1, 71, 0): "dirt",
                    (-12, 69, 0): "grass_block",
                    (-12, 70, 0): "oak_log",
                }
                blocks[(1, 69 if failure_code == "stalled" else 68, 0)] = "stone"
                if failure_code == "place_failed":
                    blocks[-1, 68, 0] = blocks.pop((-1, 69, 0))
                world = StuckStepWorld(
                    pos=(0.5, 69.0, 0.5), blocks=blocks, items={"cobblestone": 2}, block_shaft_nav=True,
                )
                ex, state = world.session()
                memo_for(state).set_mine_shaft([7, 72, 0], lowest_y=69, lowest_pos=[0, 69, 0])

                steps = drive(GatherWood(count=1), ex, state)

                climb = [s for s in steps if s.get("reason") == "mine_return_climb"]
                self.assertEqual([s["error_code"] for s in climb if s.get("error_code")], [failure_code])
                self.assertIn([-0.5, 70.0, 0.5], world.move_targets)
                self.assertEqual(world.items.get("oak_log", 0), 1)

    @staticmethod
    def _drive_mine_return(flow, ex, state) -> bool:
        result = []

        def capture():
            result.append((yield from flow))

        drive(capture(), ex, state)
        return result[0]

    @staticmethod
    def _covered_stairs(start_y: int, covered_steps: int, material: str = "stone") -> _MineWorld:
        # A rising rock face with a walkable top at the end; start with room for the bot.
        blocks = {(0, start_y - 1, 0): material, (0, start_y + 2, 0): material}
        for x in range(1, covered_steps + 2):
            fy = start_y + x - 1
            for dy in range(4 if x <= covered_steps else 1):
                blocks[x, fy + dy, 0] = material
        return _MineWorld(pos=(0.5, start_y, 0.5), blocks=blocks, items={"stone_pickaxe": 1})

    def test_return_near_reference_height_stays_in_mine_until_open_sky(self) -> None:
        for material in ("stone", "dirt"):
            with self.subTest(material=material):
                world = self._covered_stairs(start_y=62, covered_steps=1, material=material)
                ex, state = world.session()
                memo_for(state).set_mine_shaft([0, 64, 0], lowest_y=62, lowest_pos=[0, 62, 0])
                self.assertFalse(self._drive_mine_return(
                    return_to_surface_from_mine(ex, state, max_climb_steps=0), ex, state,
                ))
                self.assertTrue(self._drive_mine_return(
                    return_to_surface_from_mine(ex, state, max_climb_steps=2), ex, state,
                ))
                self.assertEqual(world.st["pos"], [2.5, 64.0, 0.5])
                self.assertNotIn((1, 65, 0), world.blocks)
                self.assertFalse(_has_solid_mine_ceiling(ex, world.st["pos"]))

    def test_stair_climb_checks_roof_after_last_step_and_keeps_climbing_past_target(self) -> None:
        world = self._covered_stairs(start_y=61, covered_steps=3)
        ex, state = world.session()
        self.assertFalse(self._drive_mine_return(
            _climb_out_stairs(ex, state, target_y=64, max_steps=2), ex, state,
        ))
        self.assertEqual(world.st["pos"][1], 63.0)
        self.assertTrue(self._drive_mine_return(
            _climb_out_stairs(ex, state, target_y=64, max_steps=2), ex, state,
        ))
        self.assertEqual(world.st["pos"], [4.5, 65.0, 0.5])
        self.assertFalse(_has_solid_mine_ceiling(ex, world.st["pos"]))

    def test_stair_climb_stops_at_height_limit_if_still_covered(self) -> None:
        world = self._covered_stairs(start_y=79, covered_steps=2)
        ex, state = world.session()
        self.assertFalse(self._drive_mine_return(
            _climb_out_stairs(ex, state, target_y=64, max_steps=3), ex, state,
        ))
        self.assertEqual(world.st["pos"][1], 80.0)
        self.assertTrue(_has_solid_mine_ceiling(ex, world.st["pos"]))

    def test_near_surface_broad_stone_roof_counts_as_mine_without_shaft_record(self) -> None:
        world = _MineWorld(pos=(0.5, 59.0, 0.5), blocks={
            (x, 61, z): "stone" for x, z in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))
        })
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0], dimension="overworld")
        self.assertTrue(is_underground_in_mine(ex, state))

    def test_mine_record_only_applies_inside_recorded_descent(self) -> None:
        for record in ("shaft", "trail"):
            with self.subTest(record=record):
                world = _MineWorld(pos=(5.5, 59.0, 0.5))
                ex, state = world.session()
                if record == "shaft":
                    memo_for(state).set_mine_shaft([0, 64, 0], lowest_y=54, lowest_pos=[10, 54, 0])
                else:
                    record_mine_trail(state, [(0.5, 64.0, 0.5), (5.5, 59.0, 0.5)], scope=state.world_scope())
                self.assertTrue(is_underground_in_mine(ex, state))
                for pos in ([10.5, 59.0, 0.5], [0.5, 64.0, 0.5]):
                    world.st["pos"] = pos
                    state.set_status(world.status())
                    self.assertFalse(is_underground_in_mine(ex, state))

    def test_ceiling_probe_detects_high_cavern_roof(self) -> None:
        class BatchMineWorld(_MineWorld):
            def get_blocks_batch(self, positions, **kwargs):
                return {cell: self.get_block(cell) for cell in positions}

        world = BatchMineWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 76, 0): "stone"})
        ex, _ = world.session()
        self.assertTrue(_has_solid_mine_ceiling(ex, world.st["pos"]))

    def test_tree_canopy_and_known_shelters_are_not_mines(self) -> None:
        world = _MineWorld(pos=(0.5, 59.0, 0.5), blocks={
            (0, 63, 0): "oak_log", (0, 64, 0): "oak_leaves", (0, 65, 0): "vine",
        })
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_spawn([10, 64, 0], dimension="overworld")
        self.assertFalse(is_underground_in_mine(ex, state))
        self.assertFalse(_has_solid_mine_ceiling(ex, world.st["pos"]))

        world.blocks[0, 61, 0] = "oak_planks"
        self.assertFalse(is_underground_in_mine(ex, state))

        world.blocks[0, 61, 0] = "stone"
        memo.set_camp([0, 59, 0], dimension="overworld", shelter_tier=1)
        self.assertFalse(is_underground_in_mine(ex, state))
        world.st["pos"][1] = 55.0
        state.set_status(world.status())
        self.assertTrue(is_underground_in_mine(ex, state))
        state.set_sealed_shelter({"dim": "overworld", "pos": world.st["pos"]})
        self.assertFalse(is_underground_in_mine(ex, state))

    def test_open_sky_alone_does_not_satisfy_explicit_return_height(self) -> None:
        world = _MineWorld(pos=(0.5, 58.0, 0.5))
        ex, state = world.session()
        self.assertFalse(self._drive_mine_return(
            return_to_surface_from_mine(ex, state, target_y=64, max_climb_steps=0), ex, state,
        ))

    def test_craft_gear_underground_local_table_and_shaft_return(self) -> None:
        blocks = {(x, 33, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        blocks[(0, 36, 0)] = "stone"
        blocks.update({(x, 63, 0): "stone" for x in range(3)})
        blocks[(2, 64, 0)] = "crafting_table"
        # 1) 有富余原木 -> 就地建台并合石镐
        w1 = _MineWorld(pos=(0.5, 34.0, 0.5), blocks=dict(blocks), items={"cobblestone": 3, "stick": 2, "oak_log": 1})
        ex1, st1 = w1.session()
        memo_for(st1).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=34, lowest_pos=[0, 34, 0])
        memo_for(st1).set_camp([0, 64, 0], dimension="overworld", crafting_table=[2, 64, 0])
        drive(CraftGear(item="stone_pickaxe"), ex1, st1)
        self.assertEqual(w1.items.get("stone_pickaxe", 0), 1)
        self.assertLess(float(w1.st["pos"][1]), 40.0)

        # 2) 无木材但营地有工作台 -> 沿主矿井回营地合石镐
        reset_world_memo()
        w2 = _MineWorld(pos=(0.5, 34.0, 0.5), blocks=dict(blocks), items={"cobblestone": 3, "stick": 2})
        ex2, st2 = w2.session()
        memo_for(st2).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=34, lowest_pos=[0, 34, 0])
        memo_for(st2).set_camp([0, 64, 0], dimension="overworld", crafting_table=[2, 64, 0])
        drive(CraftGear(item="stone_pickaxe"), ex2, st2)
        self.assertEqual(w2.items.get("stone_pickaxe", 0), 1)
        self.assertGreaterEqual(float(w2.st["pos"][1]), 62.0)

    def test_hilly_forest_shelter_tolerates_1_block_elevation_and_foliage_and_levels(self) -> None:
        # 构造森林丘陵 5×5 基座：部分格低 1 格（y=62 实心）、部分格高 1 格（y=64 泥土）、夹杂草/花/低叶与室内营地箱
        blocks: dict[tuple[int, int, int], str] = {}
        for dx in range(-4, 5):
            for dz in range(-4, 5):
                blocks[(dx, 62, dz)] = "dirt"
                blocks[(dx, 63, dz)] = "grass_block"
        # 2 个 1 格低洼格（y=63 为空气，y=62 为实心泥土 -> 需垫平）
        del blocks[(-2, 63, -2)]
        del blocks[(-2, 63, -1)]
        # 2 个 1 格凸起格（y=64 为泥土 -> 需削平）
        blocks[(2, 64, 1)] = "dirt"
        blocks[(1, 64, 0)] = "grass_block"
        # 草、花与低矮树叶
        blocks[(0, 64, 0)] = "short_grass"
        blocks[(2, 64, -2)] = "dandelion"
        blocks[(-1, 65, 1)] = "oak_leaves"
        # 室内已有营地箱（必须保留，不得挖掘！）
        blocks[(-1, 64, -1)] = "chest"

        world = _HillyShelterWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"cobblestone": 64, "dirt": 8, "oak_door": 1},
        )
        ex, state = world.session()
        memo_for(state).set_camp([0, 64, 0], dimension="overworld", chest=[-1, 64, -1])

        self.assertTrue(_site_is_valid(ex, 0, 64, 0, radius=2))
        ev = evaluate_shelter_site(ex, 0, 64, 0, radius=2)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(set(ev["pad_cells"]), {(-2, 63, -2), (-2, 63, -1)})
        self.assertEqual(set(ev["trim_cells"]), {(2, 64, 1), (1, 64, 0)})

        drive(BuildSpawnShelter(mode="tier1_shelter"), ex, state)
        # 营地箱完好无损
        self.assertEqual(world.blocks.get((-1, 64, -1)), "chest")
        self.assertNotIn((-1, 64, -1), world.dug_cells)
        # 1 格低洼已垫平为实心
        self.assertIn(world.blocks.get((-2, 63, -2)), ("dirt", "cobblestone"))
        self.assertIn(world.blocks.get((-2, 63, -1)), ("dirt", "cobblestone"))
        # 避难所成功升级 Tier 1
        camp = memo_for(state).get_camp(dimension="overworld")
        self.assertGreaterEqual(int(camp["shelter_tier"]), 1)

    def test_shelter_site_probes_variable_surface_y_and_rejects_water_or_cliff(self) -> None:
        # 出生点 (0, 64, 0) 中心有水不可建；r=10 处 (10, 67, 0) 为高 3 格的丘陵平坦斑块
        blocks: dict[tuple[int, int, int], str] = {}
        blocks[(0, 63, 0)] = "water"
        for dx in range(-3, 4):
            for dz in range(-3, 4):
                blocks[(10 + dx, 66, dz)] = "grass_block"
        blocks[(10, 68, 0)] = "oak_leaves"  # The center is not an approach stance before clearing.
        world = _HillyShelterWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={"cobblestone": 64})
        move = world.move_to

        def reach_hill_step(*args, pos, rng, **kwargs):
            self.assertEqual(tuple(pos), (9.5, 67.0, 0.5))
            self.assertEqual(rng, 0)
            world.move_to = move
            return move(*args, pos=pos, rng=rng, **kwargs)

        world.move_to = reach_hill_step
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0], dimension="overworld")

        # 含水点拒绝；悬崖（y=63、y=62 均空）拒绝；丘陵高地 (10, 67, 0) 自动探出并建房
        self.assertFalse(_site_is_valid(ex, 0, 64, 0, radius=2))
        self.assertFalse(_site_is_valid(ex, -10, 64, 0, radius=2))
        self.assertTrue(_site_is_valid(ex, 10, 67, 0, radius=2))

        with patch("mcagent.skills.shelter_site.section_blocks", new=prefetch_grid):
            drive(BuildSpawnShelter(mode="tier1_shelter"), ex, state)
        camp = memo_for(state).get_camp(dimension="overworld")
        self.assertEqual(camp["pos"], [10, 67, 0])
        self.assertGreaterEqual(int(camp["shelter_tier"]), 1)

    def test_shelter_site_prefers_flat_first_ring_over_two_edit_priority_site(self) -> None:
        blocks = {(x, y, z): "dirt" for x in range(-2, 3) for z in range(-2, 3) for y in (62, 63)}
        del blocks[(-2, 63, -2)]  # pad at a sampled corner
        blocks[(0, 64, 1)] = "dirt"  # trim outside the coarse sample
        blocks.update({(x, 63, z): "grass_block" for x in range(2, 7) for z in range(-2, 3)})
        blocks[4, 63, 3] = "grass_block"  # supported exit beyond the new shelter wall
        world = _HillyShelterWorld(blocks=blocks)
        ex, state = world.session()

        scanned = set()
        with patch("mcagent.skills.shelter_site.section_blocks", new=partial(prefetch_grid, scanned=scanned)):
            center = select_shelter_center(ex, state, "overworld")

        self.assertEqual(center, (4, 64, 0))
        self.assertNotIn((18, 63, 0), scanned)
        self.assertEqual(evaluate_shelter_site(ex, *center)["edit_cost"], 0)

    def test_shelter_site_rejects_fluid_in_sampled_and_unsampled_columns(self) -> None:
        for water_pos in ((-2, 64, -2), (1, 64, 1)):
            with self.subTest(water_pos=water_pos):
                blocks = {(x, 63, z): "grass_block" for x in range(-2, 7) for z in range(-2, 3)}
                blocks[water_pos] = "water"
                world = _HillyShelterWorld(blocks=blocks)
                ex, state = world.session()

                self.assertEqual(select_shelter_center(ex, state, "overworld"), (4, 64, 0))
                if water_pos == (-2, 64, -2):
                    self.assertNotIn((1, 63, 1), world.block_reads)

    def test_shelter_site_bounds_reads_and_keeps_best_when_no_two_edit_site_exists(self) -> None:
        blocks = {(x, 63, z): "grass_block" for x in range(-40, 41) for z in range(-40, 41)}
        blocks.update({(x, 64, z): "dirt" for x in range(-39, 40, 2) for z in range(-39, 40, 2)})
        world = _HillyShelterWorld(blocks=blocks)
        ex, state = world.session()

        self.assertEqual(select_shelter_center(ex, state, "overworld"), (0, 64, 0))
        self.assertLess(len(world.block_reads), 500)

    def test_cli_stop_on_death_flag_defaults_false_and_parses_true(self) -> None:
        parser = build_parser()
        self.assertFalse(parser.parse_args([]).stop_on_death)
        self.assertTrue(parser.parse_args(["--stop-on-death"]).stop_on_death)

    def test_engine_stop_on_death_exits_cleanly_records_context_and_disconnects(self) -> None:
        class _DyingSkill(Skill):
            name = "dying_skill_stub"
            description = "stub"
            goal = "test:die"
            verified = "offline"

            def run(self, ex, state):
                yield {"op": "move_to"}
                client.dead = True
                raise ApiError("dead", "player killed by skeleton")

        class _FakeClient:
            def __init__(self):
                self.disconnected = False
                self.dead = False

            def wait_ready(self, timeout=120):
                return {"ready": True, "alive": True, "health": 20.0, "food": 20.0, "pos": [1.5, 64.0, 2.5], "dimension": "overworld"}

            def get_block(self, pos, *, use_cache=True):
                return {"name": "grass_block"}

            def status(self):
                if self.dead:
                    return {
                        "ready": True, "alive": False, "health": 0.0, "food": 16.0,
                        "pos": [1.5, 64.0, 2.5], "dimension": "overworld",
                        "last_death": {"cause": "shot by skeleton", "pos": [1.5, 64.0, 2.5]},
                    }
                return {"ready": True, "alive": True, "health": 20.0, "food": 20.0, "pos": [1.5, 64.0, 2.5], "dimension": "overworld"}

            def inventory(self):
                return {"items": [{"name": "iron_pickaxe", "count": 1, "slot": 0}], "empty_slots": 35}

            def events(self, since=0, limit=50):
                return {"events": [], "next": since}

            def disconnect(self):
                self.disconnected = True

        class _FakeObserver:
            tape = None
            target_goals = None
            def __init__(self):
                self.server_advancements, self.death_records, self.run_end_reason = set(), [], None
            def on_run_start(self, *_a, **_kw): pass
            def on_progress_tick(self, *_a, **_kw): pass
            def update_goals_reached(self, *_a, **_kw): pass
            def on_skill_start(self, *_a, **_kw): pass
            def on_step(self, *_a, **_kw): pass
            def on_skill_end(self, *_a, **_kw): pass
            def on_death_recovered(self, state, **kwargs): self.death_records.append(kwargs)
            def on_run_end(self, state, client=None, stop_reason="", **kwargs): self.run_end_reason = stop_reason

        class _FakePlanner:
            mode = "campaign"
            rules = SimpleNamespace(active_goals=(), completed_advancements=set(), ledger_map={})
            def select(self, state, recent_failures): return PlanDecision(_DyingSkill(), "rule", "test")
            def blocked_targets(self, *args, **kwargs): return {}
            def release_skill_materials(self): pass

        client = _FakeClient()
        state = State()
        with tempfile.TemporaryDirectory() as td:
            ex = Executor(client, state, log_path=str(Path(td) / "actions.jsonl"))
            obs = _FakeObserver()
            cfg = LoopConfig(enable_monitor=False, stop_on_death=True, disconnect_on_exit=True, enable_roadside_scan=False, max_steps=10)
            res = MainLoop(client, state, ex, _FakePlanner(), config=cfg, observer=obs, log=lambda *_: None).run()
        self.assertEqual(res.stop_reason, "death_stopped")
        self.assertEqual(res.deaths_recovered, 0)
        self.assertTrue(client.disconnected)
        self.assertEqual(obs.run_end_reason, "death_stopped")
        self.assertEqual(len(obs.death_records), 1)
        self.assertEqual(obs.death_records[0]["cause"], "shot by skeleton")
        self.assertEqual(obs.death_records[0]["death_pos"], [1.5, 64.0, 2.5])


if __name__ == "__main__":
    unittest.main()
