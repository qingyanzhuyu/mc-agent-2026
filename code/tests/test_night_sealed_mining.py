"""离线单测：夜间挖矿策略、自然矿洞避让与挖穿即堵、矿井往返保持井口开放。"""
from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import mcagent.loop  # noqa: F401
from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.night_mine_work import mine_supply_candidates
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import CraftGear, CraftTableStanceBlocked, MineStone, StoneSiteBlocked
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import base as skill_base
from mcagent.skills.diamond import CraftDiamondGear, MineDiamond
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.iron_gear import CraftCopperGear, CraftIronGear, copper_gear_candidates
from mcagent.skills.mine_return import is_in_known_mine, recorded_mine_waypoints, return_to_surface_from_mine
from mcagent.skills.mine_shaft import (
    branch_mine_level,
    column_touches_natural_cave,
    horizontal_step,
    navigate_to_shaft,
    plug_cave_breach,
)
from mcagent.skills.mine_shelter import (
    can_seal_mine, mine_night_site, mine_work_candidates, mine_work_safe, open_mine_shelter, seal_mine,
)
from mcagent.skills.mining import MineStepUnsafe, covered_work_footing, mine_step
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.shelter_work import SmeltShelterIron, shelter_work_candidates
from mcagent.skills.sightline import block_cell
from mcagent.skills.surface_return import ReturnToSurface, confirmed_surface
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from tests.test_night_mine_materials import MaterialsMine
from test_underground_night import MineWorld, actions


class _TunnelWorld(GridWorld):
    """实心岩体地下世界（默认全石块，可局部挖空矿道或嵌入自然洞穴）。"""

    def __init__(self, *, pos=(0.5, 50.0, 0.5), overrides=None, items=None, surface_y=64):
        super().__init__(pos=pos, items=items or {"stone_pickaxe": 1, "cobblestone": 16})
        self.st["dimension"] = "overworld"
        self.st["on_ground"] = True
        self.st["held"] = {"name": "stone_pickaxe"}
        self.surface_y = surface_y
        self.overrides: dict[tuple[int, int, int], str] = dict(overrides or {})
        self.dug: list[tuple[int, int, int]] = []
        self.placed: list[tuple[str, tuple[int, int, int]]] = []

    def get_block(self, pos):
        key = (int(pos[0]), int(pos[1]), int(pos[2]))
        if key in self.overrides:
            name = self.overrides[key]
            return {"name": name, "pos": list(key), "diggable": name not in ("air", "cave_air", "bedrock")}
        if key[1] >= self.surface_y:
            return {"name": "air", "pos": list(key), "diggable": False}
        return {"name": "stone", "pos": list(key), "diggable": True}

    def get_blocks_batch(self, positions, **kw):
        return {(int(p[0]), int(p[1]), int(p[2])): self.get_block(p) for p in positions}

    def find_blocks(self, types=None, radius=16, limit=8):
        return {"blocks": []}

    def get_entities(self, radius=32, types=None):
        mob = self.st.get("nearest_hostile")
        return {"entities": [mob] if mob and mob["dist"] <= radius and (not types or mob["name"] in types) else []}

    def equip(self, item, slot="hand", *, stop_on=None):
        self.st["held"] = {"name": item}
        return {"equipped": item, "slot": slot}

    def move_to(self, x=None, z=None, *, y=None, pos=None, rng=1, timeout=None, retries=None, stop_on=None, entity_id=None):
        if pos is not None:
            self.st["pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
        elif x is not None and z is not None:
            self.st["pos"] = [float(x), float(y if y is not None else self.st["pos"][1]), float(z)]
        return {"pos": list(self.st["pos"])}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        key = (int(pos[0]), int(pos[1]), int(pos[2]))
        old = self.get_block(key)["name"]
        self.overrides[key] = "air"
        self.dug.append(key)
        if collect and old == "stone":
            self.items["cobblestone"] = self.items.get("cobblestone", 0) + 1
        return {"dug": old}  # §4.2: the dug block's coordinates are not the player's position.

    def place(self, item, pos=None, *, stop_on=None):
        key = (int(pos[0]), int(pos[1]), int(pos[2]))
        self.overrides[key] = item
        self.items[item] = max(0, self.items.get(item, 0) - 1)
        self.placed.append((item, key))
        return {"placed": item, "pos": list(key)}


def _run_gen(gen):
    steps = []
    try:
        while True:
            steps.append(next(gen))
    except StopIteration as stop:
        return steps, stop.value


def _make_night_state(
    *,
    items=None,
    is_day=False,
    time_of_day=15000,
    health=20.0,
    food=20.0,
    armor_points=0.0,
    pos=(0.5, 64.0, 0.5),
    nearest_hostile=None,
    safe_mode=False,
) -> State:
    st = State()
    st.st = {
        "ready": True,
        "alive": True,
        "dimension": "overworld",
        "is_day": is_day,
        "time_of_day": time_of_day,
        "health": health,
        "food": food,
        "oxygen": 20.0,
        "armor_points": armor_points,
        "pos": list(pos),
        "on_ground": True,
        "in_water": False,
        "submerged": False,
        "in_lava": False,
        "on_fire": False,
        "nearest_hostile": nearest_hostile,
    }
    inv_items = [
        {"name": name, "count": count,
         **({"durability": [250, 250]} if name in ("iron_pickaxe", "diamond_pickaxe") else {})}
        for name, count in (items or {}).items() if count > 0
    ]
    st.inventory = {"items": inv_items, "held": inv_items[0] if inv_items else None, "empty_slots": 20}
    st.inventory_dirty = False
    if safe_mode:
        st.safe_mode_until = time.monotonic() + 60.0
    return st


class MineSideSealTests(unittest.TestCase):
    def test_one_supported_side_plug_leaves_reserve_and_reopens_at_dawn(self):
        world = MineWorld(cobble=10)
        side = (0, world.y + 1, -1)
        del world.blocks[side]
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)

        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(world.blocks[side], 'cobblestone')
        self.assertEqual(state.count('cobblestone'), 5)
        self.assertEqual({kind for kind, _ in actions(world)}, {'place'})

        world.st.update(is_day=True, time_of_day=0)
        state.refresh_status(world, max_age_s=0)
        drive(open_mine_shelter(ex, state, state.get_sealed_shelter()), ex)
        self.assertNotIn(side, world.blocks)
        self.assertIsNone(state.get_sealed_shelter())

    def test_two_stacked_side_plugs_require_support_and_four_spare_blocks(self):
        for cobble, floor, should_seal in ((10, 'stone', True), (9, 'stone', False),
                                            (10, 'air', False)):
            with self.subTest(cobble=cobble, floor=floor):
                world = MineWorld(cobble=cobble)
                side = (0, world.y, -1)
                upper = (0, world.y + 1, -1)
                del world.blocks[side], world.blocks[upper]
                world.blocks[0, world.y - 1, -1] = floor
                ex, state = world.underground_session()
                if should_seal:
                    drive(seal_mine(ex, state, state.st), ex)
                    self.assertTrue(state.is_in_sealed_shelter())
                    self.assertEqual(state.count('cobblestone'), 4)
                    self.assertLess(actions(world).index(('place', side)), actions(world).index(('place', upper)))
                else:
                    with self.assertRaises(Replan):
                        drive(seal_mine(ex, state, state.st), ex)
                    self.assertEqual(actions(world), [])

    def test_fluid_or_unconfirmed_lateral_cell_prevents_plugging_and_backtracking(self):
        for hazard in ('water', 'lava', 'torch', 'occluded'):
            with self.subTest(hazard=hazard):
                world = MineWorld(cobble=16)
                y = world.y
                del world.blocks[0, y, -1], world.blocks[0, y + 1, -1], world.blocks[0, y, 1]
                world.blocks[0, y + 1, 1] = hazard
                ex, state = world.underground_session()
                with self.assertRaisesRegex(Replan, '矿道横向存在未确认实体的侧壁或液体'):
                    drive(seal_mine(ex, state, state.st), ex)
                self.assertEqual(actions(world), [])
                self.assertIsNone(state.get_sealed_shelter())

    def test_three_side_holes_use_nearest_sealable_recorded_tread(self):
        for steps in (1, 2):
            with self.subTest(steps=steps):
                world = MineWorld(cobble=16)
                y = world.y
                for x in range(1 - steps, 1):
                    del world.blocks[x, y, -1], world.blocks[x, y + 1, -1], world.blocks[x, y, 1]
                if steps == 2:
                    # The next uphill stair is air at its feet and head.
                    del world.blocks[-3, y + 1, 0], world.blocks[-3, y + 2, 0]
                ex, state = world.underground_session()
                drive(seal_mine(ex, state, state.st), ex)

                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(state.get_sealed_shelter()['pos'], (-steps, y, 0))
                self.assertEqual(actions(world)[:steps],
                                 [('move_to', (0.5 - step, float(y), 0.5)) for step in range(1, steps + 1)])
                self.assertTrue(all(kind == 'place' and z == 0 for kind, (_, _, z) in actions(world)[steps:]))
                self.assertNotIn((0, y, -1), world.blocks)

    @staticmethod
    def _gravel_stair(gravel_treads, *, blocked_floor=False, adjacent_hazard=None):
        world = MineWorld(y=9, cobble=16)
        y = world.y
        route = [(-step, y + step, 0) for step in range(8, -1, -1)]
        for step in range(9):
            x, level = -step, y + step
            for z in (-1, 0, 1):
                for h in range(level - 1, level + 4):
                    world.blocks[x, h, z] = 'stone'
            for h in range(level, level + 3):
                del world.blocks[x, h, 0]
            if step < gravel_treads:
                world.blocks[x, level, 1] = 'gravel'
        if blocked_floor:
            world.blocks[-2, y + 1, 0] = 'gravel'
        if adjacent_hazard:
            world.blocks[0, y, -1] = adjacent_hazard
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        return world, ex, state

    def test_gravel_walls_use_nearest_sealable_stair_within_six_treads(self):
        for steps in (3, 6):
            with self.subTest(steps=steps):
                world, ex, state = self._gravel_stair(steps)
                y = world.y
                drive(seal_mine(ex, state, state.st), ex)

                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(state.get_sealed_shelter()['pos'], (-steps, y + steps, 0))
                self.assertEqual(actions(world)[:steps],
                                 [('move_to', (0.5 - i, float(y + i), 0.5)) for i in range(1, steps + 1)])
                rear = (-steps - 1, y + steps + 1, 0)
                self.assertEqual(world.blocks[rear], 'cobblestone')
                self.assertEqual(world.blocks[rear[0], rear[1] + 1, rear[2]], 'cobblestone')
                self.assertEqual(world.blocks[0, y, 1], 'gravel')

    def test_gravel_retreat_preserves_search_bound_and_tread_safety(self):
        for gravel_treads, blocked_floor in ((7, False), (3, True)):
            with self.subTest(gravel_treads=gravel_treads, blocked_floor=blocked_floor):
                world, ex, state = self._gravel_stair(gravel_treads, blocked_floor=blocked_floor)
                with self.assertRaisesRegex(Replan, '矿道横向存在未确认实体的侧壁或液体'):
                    drive(seal_mine(ex, state, state.st), ex)
                self.assertEqual(actions(world), [])
                self.assertIsNone(state.get_sealed_shelter())

    def test_gravel_does_not_mask_an_adjacent_fluid(self):
        world, ex, state = self._gravel_stair(1, adjacent_hazard='water')
        with self.assertRaisesRegex(Replan, '矿道横向存在未确认实体的侧壁或液体'):
            drive(seal_mine(ex, state, state.st), ex)
        self.assertEqual(actions(world), [])
        self.assertIsNone(state.get_sealed_shelter())


class CaveAvoidanceAndPluggingTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        skill_base._COOLDOWN.clear()

    def test_detects_cave_air_and_enclosed_air_pocket_without_false_positive_in_solid(self) -> None:
        # 1) 全实心矿道：玩家站在 (0, 50, 0)，自身净空 (0, 50..51, 0) 为 air
        overrides = {(0, 50, 0): "air", (0, 51, 0): "air"}
        w_solid = _TunnelWorld(pos=(0.5, 50.0, 0.5), overrides=overrides)
        ex, _ = w_solid.session()
        self.assertFalse(column_touches_natural_cave(ex, [(1, 50, 0), (1, 51, 0)], known_air=[(0, 50, 0), (0, 51, 0)], player_cell=(0, 50, 0)))

        # 2) 前方 (2, 50, 0) 为 cave_air -> 识别为紧邻自然矿洞
        w_cave_air = _TunnelWorld(pos=(0.5, 50.0, 0.5), overrides={**overrides, (2, 50, 0): "cave_air"})
        ex2, _ = w_cave_air.session()
        self.assertTrue(column_touches_natural_cave(ex2, [(1, 50, 0), (1, 51, 0)], known_air=[(0, 50, 0), (0, 51, 0)], player_cell=(0, 50, 0)))

        # 3) 封闭岩体内前方存在 2+ 连通 air 洞室 -> 识别为自然矿洞
        w_air_cave = _TunnelWorld(pos=(0.5, 50.0, 0.5), overrides={**overrides, (2, 50, 0): "air", (3, 50, 0): "air"})
        ex3, _ = w_air_cave.session()
        self.assertTrue(column_touches_natural_cave(ex3, [(1, 50, 0), (1, 51, 0)], known_air=[(0, 50, 0), (0, 51, 0)], player_cell=(0, 50, 0)))

    def test_plug_cave_breach_immediately_seals_dug_cell_and_mine_step_turns_away(self) -> None:
        # 挖破 (1, 50, 0) 后紧贴 (2, 50, 0) cave_air -> 立即用 cobblestone 回填并触发转向
        overrides = {
            (0, 50, 0): "air", (0, 51, 0): "air", (0, 52, 0): "air",
            (2, 49, 0): "cave_air", (2, 50, 0): "cave_air",
        }
        w = _TunnelWorld(pos=(0.5, 50.0, 0.5), overrides=overrides)
        ex, state = w.session()

        with self.assertRaises(MineStepUnsafe) as caught:
            list(mine_step(ex, state, [1, 49, 0]))
        self.assertEqual(caught.exception.stage, "cut")
        # 挖破的格被立即回填实心方块，没有继续踏入
        self.assertTrue(any(item == "cobblestone" for item, _ in w.placed))
        self.assertEqual(w.st["pos"], [0.5, 50.0, 0.5])

        # horizontal_step 同样支持挖穿即堵
        w2 = _TunnelWorld(pos=(0.5, 50.0, 0.5), overrides={(0, 50, 0): "air", (0, 51, 0): "air", (2, 51, 0): "cave_air"})
        ex2, st2 = w2.session()
        with self.assertRaises(MineStepUnsafe):
            list(horizontal_step(ex2, st2, [1, 50, 0], avoid_caves=False, plug_caves=True))
        self.assertEqual(w2.overrides.get((1, 51, 0)), "cobblestone")

    def test_branch_mine_level_steers_away_from_cave_direction(self) -> None:
        # +X 主干道前方存在自然矿洞 cave_air，鱼骨挖矿法应安全开凿左右支道且不得向 +X 挖入矿洞
        overrides = {
            (0, 50, 0): "air", (0, 51, 0): "air",
            (2, 50, 0): "cave_air", (2, 51, 0): "cave_air",
        }
        w = _TunnelWorld(pos=(0.5, 50.0, 0.5), overrides=overrides)
        ex, state = w.session()
        memo_for(state).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=50, lowest_pos=[0, 50, 0], heading=(1, 0))
        _run_gen(branch_mine_level(
            ex, state, level_y=50, target_ores=("iron_ore",), max_length=2, scan_stride=2, dimension="overworld",
        ))
        # 不得向 +X (1, 50, 0) 挖入矿洞，且左右支道均已开凿
        self.assertNotIn((1, 50, 0), w.dug)
        self.assertIn((0, 50, 1), w.dug)
        self.assertIn((0, 50, -1), w.dug)

    def test_herringbone_digs_16_left_and_16_right_then_advances_spine_by_3(self) -> None:
        # 默认鱼骨挖矿法：固定 Y=-58 层，左支道笔直 16 格 (+Z) -> 回主干道 -> 右支道笔直 16 格 (-Z) -> 主干道推进 3 格 (+X)
        overrides = {(0, -58, 0): "air", (0, -57, 0): "air"}
        w = _TunnelWorld(
            pos=(0.5, -58.0, 0.5),
            overrides=overrides,
            items={"iron_pickaxe": 1, "cobblestone": 16},
        )
        w.st["held"] = {"name": "iron_pickaxe"}
        ex, state = w.session()
        memo_for(state).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=-58, lowest_pos=[0, -58, 0], heading=(1, 0))

        steps1, hits1 = _run_gen(branch_mine_level(
            ex, state, level_y=-58, target_ores=("deepslate_diamond_ore",),
            allowed_picks=frozenset({"iron_pickaxe"}), dimension="overworld",
        ))
        self.assertEqual(hits1, [])
        dug_set = set(w.dug)
        # 左支道 z=1..16、右支道 z=-1..-16 全部开凿 1x2 通道，且未越界到 17
        for z in range(1, 17):
            self.assertIn((0, -58, z), dug_set)
            self.assertIn((0, -57, z), dug_set)
        for z in range(-16, 0):
            self.assertIn((0, -58, z), dug_set)
            self.assertIn((0, -57, z), dug_set)
        self.assertNotIn((0, -58, 17), dug_set)
        self.assertNotIn((0, -58, -17), dug_set)
        # 主干道推进 3 格到 x=3（保留 x=1, x=2 两格实心岩壁）
        for x in (1, 2, 3):
            self.assertIn((x, -58, 0), dug_set)
        self.assertEqual(w.st["pos"], [3.5, -58.0, 0.5])
        self.assertTrue(any(s.get("reason") == "herringbone_return_spine" for s in steps1))

        # 第二节鱼骨从 x=3 起步，左 16 + 右 16 与第一节间隔 2 格实心岩壁互不重叠，完成后推进到 x=6
        _, hits2 = _run_gen(branch_mine_level(
            ex, state, level_y=-58, target_ores=("deepslate_diamond_ore",),
            allowed_picks=frozenset({"iron_pickaxe"}), dimension="overworld",
        ))
        self.assertEqual(hits2, [])
        dug_set2 = set(w.dug)
        self.assertIn((3, -58, 16), dug_set2)
        self.assertIn((3, -58, -16), dug_set2)
        # 岩壁 x=1, x=2 在支道侧未被挖穿
        self.assertNotIn((1, -58, 5), dug_set2)
        self.assertNotIn((2, -58, -5), dug_set2)
        self.assertEqual(w.st["pos"], [6.5, -58.0, 0.5])

    def test_herringbone_stops_cave_rib_and_still_completes_opposite_16_rib(self) -> None:
        # 左支道 z=5 处为自然矿洞 cave_air -> 左支道在 z=3 处安全止步不打穿，回主干道后仍完整挖完右支道 16 格
        overrides = {
            (0, 16, 0): "air", (0, 17, 0): "air",
            (0, 16, 5): "cave_air", (0, 17, 5): "cave_air",
        }
        w = _TunnelWorld(pos=(0.5, 16.0, 0.5), overrides=overrides)
        ex, state = w.session()
        memo_for(state).set_mine_shaft([0, 64, 0], dimension="overworld", lowest_y=16, lowest_pos=[0, 16, 0], heading=(1, 0))

        _run_gen(branch_mine_level(
            ex, state, level_y=16, target_ores=("iron_ore",), dimension="overworld",
        ))
        dug_set = set(w.dug)
        self.assertIn((0, 16, 3), dug_set)
        self.assertNotIn((0, 16, 4), dug_set)  # 紧邻 cave_air 的第 4 格未被挖穿
        for z in range(-16, 0):
            self.assertIn((0, 16, z), dug_set)
        self.assertEqual(w.st["pos"], [3.5, 16.0, 0.5])


class OpenShaftEntranceTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        skill_base._COOLDOWN.clear()

    def test_prospect_and_round_trip_leave_the_shaft_entrance_open(self) -> None:
        world = _TunnelWorld(pos=(0.5, 64.0, 0.5))
        world.st["is_day"] = False
        ex, state = world.session()
        memo = memo_for(state)
        prospect = SmeltIron(count=1)._prospect(ex, state, _OreExclusions(), in_reach_only=False)
        self.addCleanup(prospect.close)

        def descend():
            for step in prospect:
                yield step
                shaft = memo.get_mine_shaft(dimension="overworld")
                if shaft is not None and shaft["lowest_y"] == 59:
                    prospect.close()
                    return
            self.fail("iron prospect did not descend five steps")

        drive(descend(), ex)
        self.assertEqual(world.placed, [])
        self.assertEqual(world.st["pos"], [5.5, 59.0, 0.5])
        for x in range(1, 6):
            for dy in (0, 1, 2):
                self.assertEqual(world.get_block([x, 64 - x + dy, 0])["name"], "air")

        # Re-enter on the real prospect trail before a successful return consumes it.
        world.st["pos"] = [0.5, 64.0, 0.5]
        ex.acts.clear()
        drive(navigate_to_shaft(ex, state, target_y=59, dimension="overworld"), ex)
        self.assertEqual(world.st["pos"], [5.5, 59.0, 0.5])

        def return_trip():
            self.assertTrue((yield from return_to_surface_from_mine(ex, state)))

        drive(return_trip(), ex)
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        self.assertNotIn("dig", ex.acts)
        self.assertNotIn("place", ex.acts)

    def test_confirmed_surface_on_saved_route_does_not_offer_mine_seal(self):
        route = tuple((x, 65 - x, 0) for x in range(6)) + ((6, 60, 0),)
        exit_cell, slope, deep = route[1], route[2], route[-1]
        world = _TunnelWorld(
            pos=(1.5, 64, 0.5),
            overrides={(x, y + dy, z): "air" for x, y, z in route for dy in (0, 1)},
        )
        world.st.update(is_day=False, time_of_day=15000)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=deep, heading=(1, 0), route=route)

        drive(ReturnToSurface(), ex, state)
        self.assertEqual(confirmed_surface(state), exit_cell)
        for cell in (exit_cell, slope):
            with self.subTest(cell=cell):
                x, y, z = cell
                world.st["pos"] = [x + 0.5, y, z + 0.5]
                state.set_status(world.status())
                self.assertTrue(is_in_known_mine(state, state.pos, recorded_only=True))
                self.assertIsNone(mine_night_site(state, state.st))
                self.assertFalse(can_seal_mine(state, state.st))

        world.st["pos"] = [6.5, 60, 0.5]
        state.set_status(world.status())
        self.assertEqual(mine_night_site(state, state.st), route[-2])
        self.assertTrue(can_seal_mine(state, state.st))
        drive(seal_mine(ex, state, state.st), ex)
        self.assertEqual(world.placed, [("cobblestone", (5, 60, 0)), ("cobblestone", (5, 61, 0))])


class NightCheckMiningPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        skill_base._COOLDOWN.clear()

    def test_night_priority_sleep_over_mining_over_emergency_shelter(self) -> None:
        planner = RulePlanner(min_verified="live")

        # 1) 有床且处于睡眠窗口 -> 仍优先睡觉
        st_bed = _make_night_state(items={"white_bed": 1, "iron_pickaxe": 1}, time_of_day=15000)
        dec_bed = planner.choose_survival_or_safe_mode(st_bed)
        assert dec_bed is not None and dec_bed.skill is not None
        self.assertEqual(dec_bed.skill.name, "sleep_in_bed")

        # 2) 夜间无床 + 铁镐 + 健康 + 已知矿道 -> 采钻
        st_dia = _make_night_state(items={"iron_pickaxe": 1, "stone_sword": 1}, pos=(2.5, 62, 0.5))
        memo_for(st_dia).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0), heading=(1, 0))
        dec_dia = planner.choose_survival_or_safe_mode(st_dia)
        assert dec_dia is not None and dec_dia.skill is not None
        self.assertEqual(dec_dia.skill.name, "mine_diamond")

        # 3) 夜间无床 + 石镐 + 熔炉 + 已进入矿道 -> 采铁冶炼
        st_iron = _make_night_state(items={"stone_pickaxe": 1, "furnace": 1, "coal": 4}, pos=(2.5, 62, 0.5))
        memo_for(st_iron).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0), heading=(1, 0))
        dec_iron = planner.choose_survival_or_safe_mode(st_iron)
        assert dec_iron is not None and dec_iron.skill is not None
        self.assertEqual(dec_iron.skill.name, "smelt_iron")

        # 4) 夜间无床 + 木镐 -> 采开局圆石；mine_stone 已是 live，比赛服与本地菜单一致（12-01）
        st_wood = _make_night_state(items={"wooden_pickaxe": 1}, time_of_day=15000)
        dec_wood = RulePlanner(min_verified="offline").choose_survival_or_safe_mode(st_wood)
        assert dec_wood is not None and dec_wood.skill is not None
        self.assertEqual(dec_wood.skill.name, "mine_stone")
        dec_live = planner.choose_survival_or_safe_mode(st_wood)
        assert dec_live is not None and dec_live.skill is not None
        self.assertEqual(dec_live.skill.name, "mine_stone")

        # 5) 夜间无床 + 无镐 -> 退回应急挖洞避险（开局夜间短程补木已用过；gather_wood 12-01 起是 live）
        planner._night_wood_attempted = True
        st_empty = _make_night_state(items={"stone_sword": 1}, time_of_day=15000)
        dec_empty = planner.choose_survival_or_safe_mode(st_empty)
        assert dec_empty is not None and dec_empty.skill is not None
        self.assertEqual(dec_empty.skill.name, "night_shelter")

        # 6) 夜间无床 + 持镐但残血 (hp=9 <= 10, food=16 无法自然回血) -> 退回应急挖洞避险
        st_low_hp = _make_night_state(items={"stone_pickaxe": 1}, health=9.0, food=16.0, time_of_day=15000)
        dec_low = planner.choose_survival_or_safe_mode(st_low_hp)
        assert dec_low is not None and dec_low.skill is not None
        self.assertEqual(dec_low.skill.name, "night_shelter")
        # 7) 夜间无床 + 持镐但处于 safe_mode -> 退回应急挖洞避险
        st_safe = _make_night_state(items={"stone_pickaxe": 1}, safe_mode=True, time_of_day=15000)
        dec_safe = planner.choose_survival_or_safe_mode(st_safe)
        assert dec_safe is not None and dec_safe.skill is not None
        self.assertEqual(dec_safe.skill.name, "night_shelter")

        # 8) 夜间无床 + 持镐但敌怪已逼近至 7.5m -> 紧急直接挖洞封口而非开慢速阶梯
        st_mob = _make_night_state(
            items={"stone_pickaxe": 1},
            nearest_hostile={"name": "zombie", "dist": 7.5},
            time_of_day=15000,
        )
        dec_mob = planner.choose_survival_or_safe_mode(st_mob)
        assert dec_mob is not None and dec_mob.skill is not None
        self.assertEqual(dec_mob.skill.name, "night_shelter")

    def test_clear_night_surface_shelters_before_opening_iron_or_stone_stairs(self):
        for pick, cooling in (("stone_pickaxe", False), ("iron_pickaxe", True)):
            with self.subTest(pick=pick, iron_cooling=cooling), patch.dict(skill_base._COOLDOWN, clear=True):
                if cooling:
                    SmeltIron().mark_failed()
                state = _make_night_state(
                    pos=(0.5, 88, 0.5),
                    items={pick: 1, "stone_sword": 1, "furnace": 1, "coal": 4, "shield": int(cooling)},
                )
                # Standing at an old entrance after relog is not the same as being down in the mine.
                memo_for(state).set_mine_shaft((0, 88, 0), lowest_y=86, lowest_pos=(2, 86, 0), heading=(1, 0))
                decision = RulePlanner().choose(state)
                self.assertIsInstance(decision.skill, NightShelter, decision.reason)

    def test_clear_night_surface_shelters_before_recovering_a_blocked_mine(self):
        state = _make_night_state(
            pos=(0.5, 63, 0.5),
            items={"stone_pickaxe": 1, "stone_sword": 1, "shield": 1, "furnace": 1, "coal": 4},
        )
        planner = RulePlanner()
        planner.record_environment_block(
            MineStone(count=12),
            StoneSiteBlocked(stair_steps=0, approach_moves=0, canopy_cell=(0, 63, 0)),
            state,
        )
        decision = planner.choose(state)
        self.assertIsInstance(decision.skill, NightShelter, decision.reason)

    def test_night_surface_does_not_revert_to_iron_mining_when_shelter_is_cooling(self):
        state = _make_night_state(items={"stone_pickaxe": 1, "furnace": 1, "coal": 4})
        planner = RulePlanner()
        NightShelter().mark_failed()
        decision = planner.choose(state)
        self.assertIsNone(decision.skill, decision.reason)
        skill_base._COOLDOWN.clear()
        self.assertIsInstance(planner.choose(state).skill, NightShelter)

    def test_sealed_night_pit_still_dispatches_local_stone_mining(self):
        state = _make_night_state(items={"stone_pickaxe": 1, "stone_sword": 1, "furnace": 1, "coal": 4})
        state.set_sealed_shelter({
            "pos": state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": (0, 66, 0),
            "exit_plan": {"seal_cells": ((0, 66, 0),)},
        })
        self.assertEqual(RulePlanner().choose(state).skill.name, "mine_stone")

    def test_known_night_mine_dispatch_stops_armor_mining_after_shiny_gear_and_pick(self):
        mined = "minecraft:story/mine_diamond"
        shiny = "minecraft:story/shiny_gear"
        boots = {"feet": "diamond_boots"}
        chest = {**boots, "chest": "diamond_chestplate"}
        legs = {**chest, "legs": "diamond_leggings"}
        for pick, advancements, worn, held, target in (
            ("iron_pickaxe", (), {}, 0, 4),
            ("iron_pickaxe", (mined, shiny), boots, 2, 3),
            ("diamond_pickaxe", (mined, shiny), boots, 7, None),
            ("diamond_pickaxe", (mined, shiny), chest, 6, None),
            ("diamond_pickaxe", (mined, shiny), legs, 4, None),
        ):
            with self.subTest(pick=pick, held=held, target=target):
                state = _make_night_state(
                    pos=(0.5, -54, 0.5), items={pick: 1, "diamond": held, "crafting_table": 1},
                )
                state.set_inventory({**state.inventory, "armor": {slot: {"name": item} for slot, item in worn.items()}})
                memo_for(state).set_mine_shaft((12, 64, 0), lowest_y=-54, lowest_pos=(0, -54, 0))
                planner = RulePlanner()
                planner.completed_advancements.update({"minecraft:story/iron_tools", *advancements})
                decision = planner.choose_survival_or_safe_mode(state)
                self.assertIsNotNone(decision)
                self.assertIsNotNone(decision.skill, decision.reason)
                if target is None:
                    self.assertEqual((decision.skill.name, decision.skill.args["night_fallback"]),
                                     ("mine_stone", True))
                else:
                    self.assertEqual((decision.skill.name, decision.skill.args), ("mine_diamond", {"count": target}))

    def test_night_diamond_dispatch_requires_known_site_and_active_phase(self):
        for pos, ledger, focus in (
            ((0.5, 64, 0.5), None, None),
            ((2.5, 62, 0.5), (), None),
            ((2.5, 62, 0.5), None, "mine_stone"),
        ):
            with self.subTest(pos=pos, ledger=ledger, focus=focus):
                state = _make_night_state(pos=pos, items={"iron_pickaxe": 1, "crafting_table": 1})
                memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0), heading=(1, 0))
                planner = RulePlanner(target_goal=focus, **({} if ledger is None else {"ledger": ledger}))
                self.assertNotEqual(getattr(planner.choose(state).skill, "name", None), "mine_diamond")

    def test_cooling_diamond_phase_does_not_block_safe_night_stone_work(self):
        state = _make_night_state(pos=(2.5, 62, 0.5), items={"iron_pickaxe": 1, "cobblestone": 15})
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0), heading=(1, 0))
        MineDiamond().mark_failed()
        SmeltIron().mark_failed()
        skill = RulePlanner().choose(state).skill
        self.assertEqual((skill.name, skill.args["night_fallback"]), ("mine_stone", True))

    def test_immediate_food_precedes_ready_diamond_work_in_known_shaft(self):
        state = _make_night_state(pos=(2.5, 62, 0.5), food=14, items={"iron_pickaxe": 1, "bread": 1})
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0), heading=(1, 0))
        self.assertEqual(RulePlanner().choose(state).skill.name, "eat_food")

    def test_middle_health_known_mine_dispatches_only_the_covered_diamond_variant(self):
        state = _make_night_state(
            pos=(2.5, 62, 0.5), health=13.4, food=20, items={"iron_pickaxe": 1, "bread": 1},
        )
        memo_for(state).set_mine_shaft((0, 64, 0), lowest_y=62, lowest_pos=(2, 62, 0), heading=(1, 0))
        self.assertFalse(MineDiamond().can_start(state))
        chosen = RulePlanner().choose_urgent_survival_or_safe_mode(state).skill
        self.assertEqual(chosen.name, "mine_diamond")
        self.assertTrue(chosen.covered_mining)
        self.assertFalse(chosen.start_from_shelter)

    def test_sealed_night_diamond_dispatch_and_wait_use_same_phase_and_cooldown(self):
        state = _make_night_state(items={"iron_pickaxe": 1, "crafting_table": 1, "diamond": 2, "cobblestone": 64})
        state.set_sealed_shelter({
            "pos": state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": (0, 66, 0),
            "exit_plan": {"seal_cells": ((0, 66, 0),)},
        })
        planner = RulePlanner(target_goal="prep_diamond_pickaxe")
        planner.completed_advancements.update({"minecraft:story/mine_diamond", "minecraft:story/shiny_gear"})
        skill = planner.choose(state).skill
        self.assertEqual((skill.name, skill.args), ("mine_diamond", {"count": 3}))
        self.assertFalse(skill.covered_mining)
        self.assertFalse(skill.start_from_shelter)
        info = state.get_sealed_shelter()
        self.assertEqual(planner._shelter_work_ready(state, info, now=100), "mine_diamond")
        state.set_sealed_shelter({**info, "mining_exhausted": True})
        covered = planner.choose(state).skill
        self.assertEqual((covered.name, covered.args["count"]), ("mine_diamond", 3))
        self.assertTrue(covered.start_from_shelter)

        state.set_sealed_shelter(info)
        MineDiamond().mark_failed()
        self.assertIsInstance(planner.choose(state).skill, NightShelter)
        self.assertIsNone(planner._shelter_work_ready(state, info, now=100))

        state.set_inventory({**state.inventory, "items": [
            {"name": "diamond_pickaxe", "count": 1, "durability": [1561, 1561]},
            {"name": "diamond", "count": 8},
            {"name": "crafting_table", "count": 1},
        ], "armor": {"feet": {"name": "diamond_boots"}}})
        armor = RulePlanner(target_goal="full_diamond_armor")
        armor.completed_advancements.update(planner.completed_advancements)
        skill = armor.choose(state).skill
        self.assertEqual((skill.name, skill.args), ("craft_diamond_gear", {"item": "diamond_chestplate"}))
        self.assertEqual(armor._shelter_work_ready(state, info, now=100), skill.name)

    def test_sealed_diamond_no_progress_reports_environment_block(self):
        world, ex, state = self._blocked_shallow_diamond_mine()
        with self.assertRaisesRegex(EnvBlocked, "封口矿段未采齐钻石且无可续掘方向") as blocked:
            drive(MineDiamond(count=4), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "covered_mining_face")
        self.assertEqual(blocked.exception.wake_on, "cell_or_inventory_changed")
        self.assertEqual(state.count("diamond"), 0)
        self.assertEqual(actions(world), [])

    @staticmethod
    def _blocked_shallow_diamond_mine():
        world = MineWorld(y=58, pick="iron_pickaxe")
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)
        info = state.get_sealed_shelter()
        for z in (-1, 1):
            for y in range(57, 60):
                world.blocks[0, y, z] = "bedrock"
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            world.blocks[x, 56, z] = "lava"
        info["descent_target_y"] = -54
        state.set_sealed_shelter(info)
        world.calls.clear()
        return world, ex, state

    def test_shallow_sealed_diamond_stop_reopens_uphill_exit_at_night(self):
        world, ex, state = self._blocked_shallow_diamond_mine()
        planner = RulePlanner()
        with self.assertRaises(EnvBlocked):
            drive(MineDiamond(count=4), ex, state)
        info = state.get_sealed_shelter()
        self.assertFalse(info.get("mining_exhausted"))
        rear = memo_for(state).mine_shelter_exit(state.world_scope(), info["pos"])
        front = set(info["exit_plan"]["seal_cells"]) - set(rear)

        # Conditions can change between the plan and the first opening action.
        leave = planner.choose(state).skill
        self.assertIsInstance(leave, NightShelter)
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 7, "pos": [-6.5, 58, 0.5]}
        with self.assertRaises(Replan):
            drive(leave, ex, state)
        self.assertEqual(actions(world), [])
        self.assertTrue(state.is_in_sealed_shelter())

        wait = planner.choose(state).skill
        self.assertIsInstance(wait, NightShelter)
        self.assertFalse(wait._wake_for_work(ex, state, state.st, info, time.monotonic()))
        world.st["nearest_hostile"] = None
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(wait._wake_for_work(ex, state, state.st, info, time.monotonic()))
        steps = drive(planner.choose(state).skill, ex, state)

        self.assertTrue(rear and front)
        self.assertEqual([step["op"] for step in steps], ["dig"] * len(rear))
        self.assertEqual(actions(world), [("dig", cell) for cell in reversed(rear)])
        self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in front))
        self.assertIsNone(state.get_sealed_shelter())
        self.assertFalse(can_seal_mine(state, state.st))
        self.assertEqual(planner.choose(state).skill.name, "return_to_surface")

    def test_optional_armor_sealed_mine_uses_scoring_budget_then_lapis_or_respects_ore_cooldown(self):
        # Enchanting needs two diamonds; a worn pick adds three for its replacement.
        # The old sealed count of four is wrong in both cases.
        for diamonds, pick_uses in ((2, 1561), (5, 250)):
            with self.subTest(diamonds=diamonds, pick_uses=pick_uses):
                world = MaterialsMine(diamond=diamonds, obsidian=4, bucket=2, shield=1)
                world.pick_uses["diamond_pickaxe"] = pick_uses
                world.blocks[0, world.y + 1, -1] = "deepslate_lapis_ore"
                ex, state = world.underground_session()
                drive(seal_mine(ex, state, state.st), ex)
                shelter = state.get_sealed_shelter()
                self.assertTrue(state.is_in_sealed_shelter())
                state.set_inventory({**state.inventory, "armor": {"feet": {"name": "diamond_boots"}}})
                planner = RulePlanner(ledger=(GOAL_MAP["mine_diamond"], GOAL_MAP["enchant_item"]))
                planner.completed_advancements.update({"minecraft:story/mine_diamond", "minecraft:story/shiny_gear"})

                work = planner._choose_night_mining_skill(state, covered=True, shelter=shelter)
                self.assertIsNotNone(work)
                self.assertIsNotNone(work.skill, work.reason)
                self.assertEqual((work.skill.name, work.skill.args["item"]), ("night_mine_branch", "lapis_lazuli"))
                with patch.dict(skill_base._COOLDOWN, {work.skill.cooldown_key(state): time.time() + 60}):
                    wait = planner._choose_night_mining_skill(state, covered=True, shelter=shelter)
                self.assertIsNone(getattr(wait, "skill", None))

    def test_sealed_kit_crafts_one_ready_item_before_continuing_covered_ore_work(self):
        world = MaterialsMine(diamond=5, bucket=2, shield=1, iron_ingot=4, flint=1)
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)
        shelter = state.get_sealed_shelter()
        planner = RulePlanner(ledger=())
        first = planner._choose_mine_supply(state, shelter, score_chain_only=True)
        self.assertEqual((first.skill.name, first.skill.args["item"]), ("craft_iron_gear", "flint_and_steel"))
        with patch.dict(skill_base._COOLDOWN, {first.skill.cooldown_key(state): time.time() + 60}):
            work = planner._choose_mine_supply(state, shelter, score_chain_only=True)
        self.assertEqual(work.skill.name, "night_mine_branch")
        self.assertEqual(work.skill.args, {"item": "prospect", "deepen": True})

    def test_score_only_sealed_supply_reserves_last_empty_bucket_and_limits_iron(self):
        lava = ("lava_bucket", "night_mine_materials", {"item": "lava_bucket"})
        iron = ("lava_bucket", "night_mine_branch", {"item": "raw_iron"})
        planner = RulePlanner(ledger=(GOAL_MAP["lava_bucket"], GOAL_MAP["enter_the_nether"]))
        for stock, expected in (
            ({"bucket": 1}, [iron, lava]),
            ({"bucket": 1, "raw_iron": 2, "iron_ingot": 1}, [lava]),
            ({"bucket": 1, "water_bucket": 1}, [lava]),
            ({"bucket": 2}, [lava]),
            ({"iron_ingot": 5}, [iron]),
            ({"raw_iron_block": 1}, []),
        ):
            with self.subTest(stock=stock):
                world = MaterialsMine(**stock)
                ex, state = world.underground_session()
                drive(seal_mine(ex, state, state.st), ex)
                self.assertEqual(
                    list(mine_supply_candidates(planner, state, state.get_sealed_shelter(), score_chain_only=True)),
                    expected,
                )

    def test_healthy_night_spawn_gets_one_wood_trip_then_crafts_and_mines(self) -> None:
        planner = RulePlanner(min_verified="offline")
        state = _make_night_state(items={})
        trip = planner.choose(state).skill
        self.assertEqual((trip.name, trip.args["count"]), ("gather_wood", 3))
        self.assertTrue(trip.args["night_start"])
        self.assertEqual(planner.choose(state).skill.name, "night_shelter")

        state.set_inventory({"items": [{"name": "oak_log", "count": 3, "slot": 0}]})
        craft = planner.choose(state).skill
        self.assertEqual((craft.name, craft.args["item"]), ("craft_gear", "wooden_pickaxe"))
        state.set_inventory({"items": [{"name": "wooden_pickaxe", "count": 1, "slot": 0},
                                       {"name": "cobblestone", "count": 15, "slot": 1}]})
        mine = planner.choose(state).skill
        self.assertEqual((mine.name, mine.args["count"]), ("mine_stone", 12))
        self.assertTrue(mine.args["night_start"])
        state.set_status({**state.snapshot(), "nearest_hostile": {"name": "zombie", "dist": 11.0}})
        self.assertEqual(planner.choose(state).skill.name, "night_shelter")

    def test_safe_mine_at_cap_waits_then_resumes_iron_after_cooldown(self):
        state = _make_night_state(pos=(0.5, 42.0, 0.5), items={
            "stone_pickaxe": 1, "stone_sword": 1, "cobblestone": 80, "furnace": 1, "coal": 4,
        })
        memo = memo_for(state)
        memo.set_mine_shaft((0, 64, 22), dimension="overworld", heading=(0, -1))
        memo.update_mine_shaft(dimension="overworld", lowest_y=42, lowest_pos=(0, 42, 0))
        planner = RulePlanner(ledger=())
        SmeltIron().mark_failed()
        wait = planner.choose(state)
        self.assertIsNone(wait.skill)
        self.assertFalse(wait.cooldown_blocked)
        skill_base._COOLDOWN.clear()
        self.assertEqual(planner.choose(state).skill.name, "smelt_iron")

    @staticmethod
    def _sealed_worksite(*, face="cobbled_deepslate", pick="stone_pickaxe", cobble=64, **items):
        blocks = {(x, y, z): "bedrock" for x in range(-1, 4) for y in range(63, 67) for z in range(-1, 2)}
        del blocks[0, 64, 0], blocks[0, 65, 0]
        blocks[1, 65, 0] = face
        blocks[2, 65, 0] = "cobbled_deepslate"
        world = ScriptedWorld(blocks=blocks, items={pick: 1, "cobblestone": cobble, **items})
        world.st.update(dimension="overworld", is_day=False, time_of_day=18000)
        ex, state = world.session()
        state.set_sealed_shelter({
            "pos": state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": (0, 66, 0),
            "exit_cells": ((-1, 65, 0),), "exit_plan": {"seal_cells": ((0, 66, 0),)},
        })
        return world, ex, state

    def test_shelter_stock_cap_leaves_food_iron_and_gear_work_available(self):
        for items, expected in (
            ({}, set()),
            ({"raw_iron": 2, "furnace": 1, "coal": 2}, {"smelt_shelter_iron"}),
            ({"beef": 2, "furnace": 1, "coal": 2}, {"gather_food"}),
            ({"iron_ingot": 3, "crafting_table": 1, "stick": 2}, {"craft_iron_gear", "craft_gear"}),
        ):
            with self.subTest(items=items):
                _, _, state = self._sealed_worksite(**items)
                info = state.get_sealed_shelter()
                self.assertEqual({name for name, _ in shelter_work_candidates(state, info)}, expected)

    def test_shelter_craft_stance_failure_does_not_wake_after_worksite_backoff(self):
        for code in ("path_not_found", "stalled"):
            with self.subTest(code=code):
                world, ex, state = self._sealed_worksite(
                    stone_sword=1, crafting_table=1, raw_iron=2, coal=2,
                )
                table = (0, 64, 1)
                del world.blocks[table]
                initial_room = {**state.get_sealed_shelter(), "work_air": (table,), "entered_at": 70.0}
                state.set_sealed_shelter(initial_room)
                world.queue("craft", ApiError(code, "工作台寻路卡停"))
                with (patch.object(world, "get_entities", return_value={"entities": []}),
                      patch("mcagent.loop.starter_skills.time") as clock):
                    clock.monotonic.return_value = 100.0
                    planner = RulePlanner(clock=clock.monotonic)
                    craft = planner.choose(state).skill
                    self.assertEqual((craft.name, craft.args), ("craft_gear", {"item": "furnace"}))
                    with self.assertRaises(CraftTableStanceBlocked) as blocked:
                        drive(craft, ex, state)
                    planner.record_environment_block(craft, blocked.exception, state)
                    self.assertEqual(ex.acts, ["place", "craft", "dig"])
                    info = state.get_sealed_shelter()
                    self.assertTrue(info["craft_worksite_blocked"])
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertNotIn("crafting_table", world.blocks.values())

                    wait = planner.choose(state).skill
                    self.assertIsInstance(wait, NightShelter)
                    for now in (blocked.exception.retry_at + 1, blocked.exception.retry_at + 61):
                        clock.monotonic.return_value = now
                        self.assertEqual(list(shelter_work_candidates(state, info, now=now)), [])
                        self.assertFalse(wait._wake_for_work(ex, state, state.snapshot(), info, now))
                        self.assertIsInstance(planner.choose(state).skill, NightShelter)
                    self.assertIsNone(planner.environment_block(craft.attempted_scope))
                    self.assertEqual(ex.acts, ["place", "craft", "dig"])

                    # Finish the old shelter lifecycle and register a fresh seal.
                    state.set_sealed_shelter(None)
                    state.set_sealed_shelter({
                        **initial_room, "entered_at": now, "work_air": (),
                        "work_stations": {"crafting_table": table},
                    })
                    fresh = state.get_sealed_shelter()
                    self.assertTrue(wait._wake_for_work(ex, state, state.snapshot(), fresh, now))
                    craft = planner.choose(state).skill
                    self.assertEqual((craft.name, craft.args), ("craft_gear", {"item": "furnace"}))
                world.assert_exhausted()

    def _sealed_gear_worksite(self, **items):
        world, ex, state = self._sealed_worksite(stone_sword=1, **items)
        table = (0, 64, 1)
        world.blocks[table] = "crafting_table"
        info = {**state.get_sealed_shelter(), "entered_at": 70.0,
                "work_stations": {"crafting_table": table}}
        state.set_sealed_shelter(info)
        return world, ex, state, info

    def test_iron_craft_path_failure_keeps_shelter_waiting_until_next_seal(self):
        world, ex, state, info = self._sealed_gear_worksite(iron_ingot=2, oak_planks=6, stick=1)
        shield = ("craft_iron_gear", {"item": "shield"})
        sword = ("craft_iron_gear", {"item": "iron_sword"})
        self.assertIn(shield, list(shelter_work_candidates(state, info, now=100.0)))
        world.queue("craft", ApiError("path_not_found", "外部工作台无法到达"))
        with patch.object(world, "get_entities", return_value={"entities": []}):
            with self.assertRaises(Replan) as blocked:
                drive(CraftIronGear(**shield[1]), ex, state)
            self.assertEqual(skill_base.failure(blocked.exception)[0], "path_not_found")
            self.assertEqual(ex.acts, ["craft"])
            blocked_info = state.get_sealed_shelter()
            self.assertTrue(blocked_info["craft_worksite_blocked"])
            self.assertEqual(blocked_info["work_stations"], info["work_stations"])
            for now in (100.0, 160.0):
                candidates = list(shelter_work_candidates(state, blocked_info, now=now))
                self.assertNotIn(shield, candidates)
                self.assertNotIn(sword, candidates)
                self.assertFalse(NightShelter()._wake_for_work(ex, state, state.snapshot(), blocked_info, now))

        state.set_sealed_shelter(None)
        state.set_sealed_shelter(fresh := {**info, "entered_at": 170.0})
        self.assertIn(shield, list(shelter_work_candidates(state, fresh, now=170.0)))
        world.assert_exhausted()

    def test_copper_and_diamond_craft_path_failure_also_block_current_seal(self):
        for skill, items in (
            (CraftCopperGear(item="copper_pickaxe"), {"copper_ingot": 3, "stick": 2}),
            (CraftDiamondGear(item="diamond_boots"), {"diamond": 4}),
        ):
            with self.subTest(skill=skill.name):
                world, ex, state, _ = self._sealed_gear_worksite(**items)
                inventory = world.inventory
                world.queue("craft", ApiError("path_not_found", "外部工作台无法到达"))
                with (patch.object(world, "get_entities", return_value={"entities": []}),
                      patch.object(world, "inventory", side_effect=lambda: {**inventory(), "empty_slots": 30})):
                    if isinstance(skill, CraftCopperGear):
                        state.set_inventory(world.inventory())
                        self.assertIn((skill.name, skill.args), list(copper_gear_candidates(state, state.snapshot())))
                    with self.assertRaises(Replan) as blocked:
                        drive(skill, ex, state)
                    self.assertEqual(skill_base.failure(blocked.exception)[0], "path_not_found")
                    self.assertTrue(state.get_sealed_shelter()["craft_worksite_blocked"])
                    self.assertEqual(ex.acts, ["craft"])
                    if isinstance(skill, CraftCopperGear):
                        state.refresh_inventory(world)
                        self.assertNotIn((skill.name, skill.args), list(copper_gear_candidates(state, state.snapshot())))
                world.assert_exhausted()

    def test_iron_craft_failure_does_not_block_unrelated_or_changed_worksite(self):
        for case in ("missing_ingredients", "left_stance", "opening", "resealed", "inventory_recipe"):
            with self.subTest(case=case):
                world, ex, state, info = self._sealed_gear_worksite(iron_ingot=2, oak_planks=6)

                def fail_craft(w, **_):
                    if case == "left_stance":
                        w.st["pos"] = [0.5, 64.0, 1.5]
                    elif case == "opening":
                        state.set_sealed_shelter({**info, "opening": True})
                    elif case == "resealed":
                        state.set_sealed_shelter({**info, "entered_at": 80.0})
                    code = case if case == "missing_ingredients" else "path_not_found"
                    raise ApiError(code, "合成失败")

                world.queue("craft", fail_craft)
                item = "shears" if case == "inventory_recipe" else "shield"
                with (patch.object(world, "get_entities", return_value={"entities": []}),
                      self.assertRaises(Replan)):
                    drive(CraftIronGear(item=item), ex, state)
                self.assertEqual(ex.acts, ["craft"])
                self.assertFalse(state.get_sealed_shelter().get("craft_worksite_blocked"))
                world.assert_exhausted()

    def test_shelter_craft_stance_block_preserves_non_table_work(self):
        world, ex, state = self._sealed_worksite(
            cobble=12, oak_planks=2, furnace=1, raw_iron=2, beef=2, coal=2,
        )
        info = {**state.get_sealed_shelter(), "craft_worksite_blocked": True}
        state.set_sealed_shelter(info)
        self.assertEqual(
            {name for name, _ in shelter_work_candidates(state, info)},
            {"gather_food", "smelt_shelter_iron", "mine_stone"},
        )

        def craft_sticks(w, *, item, count, **_):
            self.assertEqual((item, count), ("stick", 1))
            w.items["oak_planks"] -= 2
            w.items["stick"] = 4
            return {"crafted": "stick", "gained": 4, "used_table": False}

        world.queue("get_entities", {"entities": []}, {"entities": []})
        world.queue("craft", craft_sticks)
        drive(CraftGear(item="stick"), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("stick"), 4)

    def test_sealed_stone_fallback_stops_after_reaching_stock_cap(self):
        for pick, cobble in (("stone_pickaxe", 31), ("iron_pickaxe", 63)):
            with self.subTest(pick=pick, cobble=cobble):
                world, ex, state = self._sealed_worksite(pick=pick, cobble=cobble)
                planner = RulePlanner(target_goal="mine_stone")
                mine = planner.choose(state).skill
                self.assertEqual(mine.name, "mine_stone")
                drive(mine, ex, state)
                self.assertEqual(state.count("cobbled_deepslate"), 1)
                self.assertIn((2, 65, 0), world.blocks)
                self.assertNotIn("mine_stone", [name for name, _ in shelter_work_candidates(state, state.get_sealed_shelter())])

    def test_at_cap_shelter_wait_hands_off_only_safe_harvestable_ore(self):
        for face, pick, cobble, under, ready in (
            ("cobbled_deepslate", "stone_pickaxe", 32, "bedrock", False),
            ("diamond_ore", "stone_pickaxe", 80, "bedrock", False),
            ("coal_ore", "stone_pickaxe", 80, "lava", False),
            ("coal_ore", "stone_pickaxe", 32, "bedrock", True),
            ("coal_ore", "iron_pickaxe", 80, "bedrock", True),
        ):
            with self.subTest(face=face, pick=pick, under=under):
                world, ex, state = self._sealed_worksite(face=face, pick=pick, cobble=cobble)
                world.blocks[1, 64, 0] = under
                planner = RulePlanner(target_goal="mine_stone")
                wait = planner.choose(state).skill
                self.assertIsInstance(wait, NightShelter)
                world.queue("get_entities", {"entities": []})
                self.assertEqual(wait._wake_for_work(ex, state, state.snapshot(), state.get_sealed_shelter(),
                                                    time.monotonic()), ready)
                if not ready:
                    self.assertIsInstance(planner.choose(state).skill, NightShelter)
                    self.assertEqual(ex.acts, [])
                    continue

                def mine_coal(w, *, pos, collect, **_):
                    self.assertTrue(collect)
                    self.assertEqual(w.blocks.pop(tuple(pos)), "coal_ore")
                    w.items["coal"] = 1
                    return {"dug": "coal_ore"}

                world.queue("dig", mine_coal)
                mine = planner.choose(state).skill
                self.assertEqual(mine.name, "mine_stone")
                drive(mine, ex, state)
                self.assertEqual(state.count("coal"), 1)
                self.assertIn((2, 65, 0), world.blocks)
                self.assertEqual(world.blocks[0, 66, 0], "bedrock")
                self.assertIsInstance(planner.choose(state).skill, NightShelter)

    def _sealed_room(self, *, items, kind="alcove", health=20.0, nearest_hostile=None, stations=None):
        pos = (0.5, 64.0, 0.5)
        seal = ((-1, 64, 0), (-1, 65, 0))
        if kind == "surface_box":
            entrance, exit_cell = (0, 64, 0), (-1, 64, 0)
            cap = (0, 66, 0)
            shell = (cap, *((x, y, z) for x, z in ((-1, 0), (1, 0), (0, -1), (0, 1)) for y in (64, 65)))
            overrides = dict.fromkeys(shell, "cobblestone")
            plan = {"mode": kind, "exit": exit_cell, "placed": overrides.copy()}
            surface_y = 64
        else:
            entrance = exit_cell = (-2, 64, 0)
            cap = seal[-1]
            overrides = dict.fromkeys(((0, 64, 0), (0, 65, 0), *((-2, y, 0) for y in range(64, 68))), "air")
            overrides.update(dict.fromkeys(seal, "cobblestone"))
            plan = {"mode": kind, "seal_cells": seal}
            surface_y = 68
        stations = stations or {}
        overrides.update({cell: name for name, cell in stations.items()})
        world = _TunnelWorld(pos=pos, overrides=overrides, items=items, surface_y=surface_y)
        world.st.update(is_day=False, time_of_day=15000, health=health, nearest_hostile=nearest_hostile)
        ex, state = world.session()
        state.set_sealed_shelter({
            "kind": kind, "dim": "overworld", "pos": pos, "cap": cap, "entrance": entrance,
            "exit_cells": (exit_cell,), "exit_plan": plan, "work_stations": stations,
        })
        return world, ex, state

    def _run_until_mine_landing(self, skill, ex, state):
        try:
            for _ in range(12):
                if skill.step(ex, state):
                    break
                if is_in_known_mine(state, state.pos, require_record=True):
                    return
            self.fail("no verified landing")
        finally:
            skill.abort()

    def test_at_stone_cap_empty_ore_scan_wakes_for_covered_iron_without_unsealing(self):
        world, ex, state = self._sealed_room(
            items={"stone_pickaxe": 1, "stone_sword": 1, "cobblestone": 64, "furnace": 1, "coal": 4},
        )
        planner = RulePlanner()
        self.assertEqual(planner.choose(state).skill.name, "night_shelter_descent")
        # A running refuge poll can still surface a more specific ore-work candidate.
        wait = NightShelter()
        planner.configure_dispatch(wait, state)
        info = state.get_sealed_shelter()
        seals = {cell: world.get_block(cell)["name"] for cell in info["exit_plan"]["seal_cells"]}

        # Observe the actual covered ore frontier in a solid-rock room with no veins.
        self.assertTrue(wait._wake_for_work(ex, state, state.snapshot(), info, time.monotonic()))
        skill = planner.choose(state).skill
        self.assertIsInstance(skill, SmeltIron)
        self.assertTrue(skill.covered_mining)
        self.assertTrue(skill.start_from_shelter)
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(ex.acts, [])
        self._run_until_mine_landing(skill, ex, state)
        self.assertEqual(block_cell(state.pos)[1], 63)
        self.assertEqual({cell: world.get_block(cell)["name"] for cell in seals}, seals)

    def test_spent_shelter_descends_without_opening_the_exit(self):
        for pick, skill_name, spent in (
            ("stone_pickaxe", "smelt_iron", {"soft_budget_probe_at": float("inf")}),
            ("iron_pickaxe", "mine_diamond", {"mining_exhausted": True}),
        ):
            with self.subTest(pick=pick):
                world, ex, state = self._sealed_room(
                    items={pick: 1, "stone_sword": 1, "furnace": 1, "coal": 4},
                )
                if pick == "iron_pickaxe":
                    inv = world.inventory()
                    next(item for item in inv["items"] if item["name"] == pick)["durability"] = [250, 250]
                    state.set_inventory(inv)
                info = state.get_sealed_shelter()
                state.set_sealed_shelter({**info, **spent})
                planner = RulePlanner()
                wait = NightShelter()
                wait.work_ready = planner._shelter_work_ready
                self.assertTrue(wait._wake_for_work(ex, state, state.snapshot(), state.get_sealed_shelter(),
                                                    time.monotonic()))
                skill = planner.choose(state).skill
                self.assertEqual(skill.name, skill_name)
                self.assertTrue(skill.covered_mining)
                self.assertTrue(skill.start_from_shelter)
                self._run_until_mine_landing(skill, ex, state)
                landing = tuple(state.pos)
                x, y, z = block_cell(landing)
                self.assertEqual(landing, tuple(world.st["pos"]))
                self.assertEqual(y, 63)
                self.assertEqual(world.dug, [(x, cy, z) for cy in (65, 64, 63)])
                self.assertFalse(state.is_in_sealed_shelter())
                self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)), [[info["pos"], landing]])
                self.assertEqual(world.get_block((0, 63, 0))["name"], "stone")
                self.assertEqual(world.get_block((x, 62, z))["name"], "stone")
                for cell in info["exit_plan"]["seal_cells"]:
                    self.assertEqual(world.get_block(cell)["name"], "cobblestone")

    def test_spent_shelter_stops_after_first_cut_if_safety_changes(self):
        for change in ("seal", "health", "footing", "stance"):
            with self.subTest(change=change):
                world, ex, state = self._sealed_room(items={"stone_pickaxe": 1, "furnace": 1, "coal": 4})
                info = state.get_sealed_shelter()
                state.set_sealed_shelter({**info, "mining_exhausted": True})
                skill = RulePlanner().choose(state).skill
                self.assertEqual(skill.name, "smelt_iron")
                with self.assertRaises(Replan):
                    for step in skill.run(ex, state):
                        if step["op"] == "dig":
                            if change == "seal":
                                world.overrides[info["cap"]] = "air"
                            elif change == "health":
                                world.st["health"] = 13.9
                            elif change == "footing":
                                world.overrides[(0, 63, 0)] = "air"
                            else:
                                world.st["pos"] = [0.5, 64.0, 1.5]
                                world.overrides[(0, 64, 1)] = world.overrides[(0, 65, 1)] = "air"
                self.assertEqual(len(world.dug), 1)
                self.assertNotIn("move_to", ex.acts)
                self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)), [])

    def test_spent_shelter_does_not_record_failed_landing(self):
        world, ex, state = self._sealed_room(items={"stone_pickaxe": 1, "furnace": 1, "coal": 4})
        info = state.get_sealed_shelter()
        state.set_sealed_shelter({**info, "mining_exhausted": True})
        skill = RulePlanner().choose(state).skill
        self.assertEqual(skill.name, "smelt_iron")

        def miss_landing(*args, pos, **kwargs):
            world.st["pos"] = [pos[0], pos[1] - 1, pos[2]]
            return {"pos": world.st["pos"]}

        with patch.object(world, "move_to", side_effect=miss_landing), self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(len(world.dug), 3)
        self.assertEqual(ex.acts.count("move_to"), 1)
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertEqual(list(recorded_mine_waypoints(state, shelter=True)), [])

    def test_covered_diamond_requires_a_recorded_cell_but_accepts_moderate_hp_there(self):
        ore = (1, 51, 0)
        world = _TunnelWorld(pos=(0.5, 50.0, 0.5), items={"iron_pickaxe": 1}, overrides={
            (0, 50, 0): "air", (0, 51, 0): "air", ore: "diamond_ore",
        })
        world.st.update(is_day=False, time_of_day=15000, health=13.4)
        ex, state = world.session()
        skill = MineDiamond(count=1)
        skill.covered_mining = True
        memo = memo_for(state)
        memo.set_mine_shaft((14, 64, 0), lowest_y=49, lowest_pos=(-1, 49, 0), heading=(-1, 0))
        self.assertTrue(is_in_known_mine(state, state.pos))
        self.assertFalse(is_in_known_mine(state, state.pos, require_record=True))
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

        route = tuple((14 - depth, 64 - depth, 0) for depth in range(16))
        memo.set_mine_shaft(route[0], lowest_y=49, lowest_pos=route[-1], heading=(-1, 0), route=route)
        dig = world.dig

        def collect_ore(pos, collect, **kwargs):
            self.assertEqual(tuple(pos), ore)
            self.assertTrue(collect)
            world.items["diamond"] = 1
            return dig(pos, collect=collect, **kwargs)

        with patch.object(world, "find_blocks", return_value={"blocks": [{"pos": ore}]}), \
                patch.object(world, "dig", side_effect=collect_ore):
            drive(skill, ex, state)
        self.assertEqual(world.dug, [ore])
        self.assertEqual(state.count("diamond"), 1)
        self.assertNotIn("move_to", ex.acts)

    def test_covered_diamond_uses_current_tread_when_floor_is_solid_or_unread(self):
        floor, ore = (0, 49, 0), (1, 51, 0)
        route = tuple((14 - depth, 64 - depth, 0) for depth in range(15))
        for floor_reads, head, should_mine in (
            (("stone",), "air", True),
            (("snow_block",), "air", True),
            (("occluded", "occluded"), "air", True),
            (("", "occluded"), "air", True),
            (("occluded", "lava"), "air", False),
            (("lava",), "air", False),
            (("void_air",), "air", False),
            (("stone",), "lava", False),
        ):
            with self.subTest(floor_reads=floor_reads, head=head):
                world = _TunnelWorld(pos=(0.5, 50.0, 0.5), items={"iron_pickaxe": 1}, overrides={
                    (0, 50, 0): "air", (0, 51, 0): head, ore: "diamond_ore",
                })
                world.st.update(is_day=False, time_of_day=15000, health=13.4)
                ex, state = world.session()
                memo_for(state).set_mine_shaft(route[0], lowest_y=50, lowest_pos=route[-1], heading=(-1, 0), route=route)
                skill = MineDiamond(count=1)
                skill.covered_mining = True
                get_block, dig = world.get_block, world.dig
                reads = iter(floor_reads)

                def observe(pos):
                    if tuple(pos) == floor:
                        return {"name": next(reads, floor_reads[-1])}
                    return get_block(pos)

                def collect(pos, collect, **kwargs):
                    world.items["diamond"] = 1
                    return dig(pos, collect, **kwargs)

                with patch.object(world, "get_block", side_effect=observe), \
                        patch.object(world, "find_blocks", return_value={"blocks": [{"pos": ore}]}), \
                        patch.object(world, "dig", side_effect=collect):
                    if should_mine:
                        drive(skill, ex, state)
                        self.assertEqual(world.dug, [ore])
                        self.assertEqual(state.count("diamond"), 1)
                    else:
                        with self.assertRaisesRegex(Replan, "脚下干燥承重与净空"):
                            drive(skill, ex, state)
                        self.assertEqual(ex.acts, [])

    def test_covered_footing_admits_diggable_rock_in_clearance_but_not_bedrock(self):
        for head in ("stone", "bedrock"):
            with self.subTest(head=head):
                world = _TunnelWorld(overrides={(0, 50, 0): "air", (0, 51, 0): head})
                ex, _ = world.session()
                self.assertEqual(covered_work_footing(ex, (0, 50, 0)), head == "stone")

    def test_covered_diamond_descends_from_solid_snow_tread(self):
        world, ex, state = self._sealed_room(items={"iron_pickaxe": 1, "cobblestone": 16})
        world.overrides[(0, 63, 0)] = "snow_block"
        info = state.get_sealed_shelter()
        state.set_sealed_shelter({**info, "mining_exhausted": True})
        skill = MineDiamond(count=1)
        skill.covered_mining = skill.start_from_shelter = True

        self._run_until_mine_landing(skill, ex, state)

        self.assertEqual(block_cell(state.pos)[1], 63)
        self.assertEqual(world.get_block((0, 63, 0))["name"], "snow_block")
        self.assertTrue(all(world.get_block(c)["name"] == "cobblestone" for c in info["exit_plan"]["seal_cells"]))

    def test_sealed_meal_precedes_iron_at_13_point_4_hp(self):
        _, _, state = self._sealed_room(
            health=13.4, items={"bread": 1, "cooked_beef": 1, "raw_iron": 1, "furnace": 1, "coal": 1},
        )
        state.set_status({**state.snapshot(), "food": 17})
        meal = RulePlanner().choose(state).skill
        self.assertEqual(meal.name, "eat_food")
        self.assertTrue(meal.shelter_only)

    def test_sealed_meal_wakes_before_idle_furnace_without_carried_fuel(self):
        world, ex, state = self._sealed_room(
            health=13.4, items={"bread": 1, "raw_iron": 1}, stations={"furnace": (0, 64, -1)},
        )
        world.st["food"] = 17
        state.set_status(world.st)
        info = state.get_sealed_shelter()
        self.assertEqual([name for name, _ in shelter_work_candidates(state, info)],
                         ["eat_food", "smelt_shelter_iron"])
        planner = RulePlanner()
        wait = NightShelter()
        wait.work_ready = planner._shelter_work_ready
        self.assertEqual(_run_gen(wait._wait_inside(ex, state)), ([], "stay"))
        self.assertEqual(ex.acts, [])
        self.assertEqual(planner.choose(state).skill.name, "eat_food")

    def test_sealed_mining_refuses_low_health_near_zombie_and_surface_box(self) -> None:
        for kind, health, hostile in (
            ("alcove", 7.9, None),
            ("alcove", 20.0, {"name": "zombie", "dist": 3.5}),
            ("surface_box", 20.0, None),
        ):
            with self.subTest(kind=kind, health=health, hostile=hostile):
                _, _, state = self._sealed_room(
                    items={"stone_pickaxe": 1, "cobblestone": 12},
                    kind=kind, health=health, nearest_hostile=hostile,
                )
                self.assertEqual(RulePlanner().choose(state).skill.name, "night_shelter")

    def test_shallow_mine_dispatches_static_iron_only_while_safe(self):
        world = MineWorld(y=42)
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)
        furnace = (0, world.y, -1)
        world.blocks[furnace] = 'furnace'
        world.items.update(raw_iron=2, coal=1)
        world.items.pop('bread')
        state.set_inventory(world.inventory())
        info = {**state.get_sealed_shelter(), 'work_stations': {'furnace': furnace}}
        state.set_sealed_shelter(info)
        planner = RulePlanner()

        for health, hostile, hurt, ready in (
            (5.0, None, False, True),
            (3.0, None, False, False),
            (5.0, {'name': 'zombie', 'dist': 6}, False, False),
            (5.0, None, True, False),
        ):
            with self.subTest(health=health, hostile=hostile, hurt=hurt):
                world.st.update(health=health, food=4, nearest_hostile=hostile)
                state.set_status(world.status())
                if hurt:
                    state.last_hurt_at = time.monotonic() - 3.5
                    state.last_hurt_info = {'source': 'fall'}
                self.assertEqual(mine_work_safe(state, state.st, info, in_place=True), ready)
                self.assertFalse(mine_work_safe(state, state.st, info))
                choice = planner.choose(state)
                if ready:
                    self.assertEqual(choice.skill.name, SmeltShelterIron.name)
                else:
                    self.assertNotIsInstance(choice.skill, SmeltShelterIron)

    def test_shelter_iron_window_backoff_suppresses_wake_and_dispatch_until_expiry(self):
        for mine in (False, True):
            with self.subTest(mine=mine):
                items = {"raw_iron": 2, "coal": 1}
                if mine:
                    world = MineWorld(y=-25)
                    world.items.update(items)
                    world.st["time_of_day"] = 15000
                    ex, state = world.underground_session()
                    drive(seal_mine(ex, state, state.st), ex)
                    furnace, spare = (0, world.y, -1), (0, world.y, 1)
                    world.blocks.update({furnace: "furnace", spare: "blast_furnace"})
                    state.set_sealed_shelter({
                        **state.get_sealed_shelter(), "work_stations": {"furnace": furnace, "blast_furnace": spare},
                    })
                else:
                    furnace = (0, 64, -1)
                    _, _, state = self._sealed_room(items=items, stations={
                        "furnace": furnace, "blast_furnace": (0, 64, 1),
                    })
                info = state.get_sealed_shelter()
                book = lease_book_for(state)
                lease = book.register_lease(
                    furnace, input_item="raw_iron", count=1, consumer=SmeltShelterIron.name, ready_at=0,
                )
                planner = RulePlanner()
                now = time.monotonic()
                with (patch.object(book, "_clock", lambda: now),
                      patch("mcagent.skills.shelter_work.monotonic", lambda: now)):
                    self.assertTrue(SmeltShelterIron.ready_to_collect(state, info))
                    self.assertEqual(book.record_iron_window_timeout(lease), 60.0)
                    now += 59.0
                    self.assertFalse(SmeltShelterIron.ready_to_collect(state, info))
                    self.assertTrue(SmeltShelterIron.blocked(state))
                    self.assertNotIn((SmeltShelterIron.name, {}), list(shelter_work_candidates(state, info, now=now)))
                    if mine:
                        self.assertNotIn((SmeltShelterIron.name, {}), list(mine_work_candidates(state, state.st, info)))
                    self.assertNotEqual(planner._shelter_work_ready(state, info, now), SmeltShelterIron.name)

                    now += 1.0
                    self.assertTrue(SmeltShelterIron.ready_to_collect(state, info))
                    self.assertEqual(planner._shelter_work_ready(state, info, now), SmeltShelterIron.name)

    def test_healthy_sealed_cave_mines_up_to_pickaxe_stock_cap(self) -> None:
        for pick, cap in (("wooden_pickaxe", 16), ("stone_pickaxe", 32), ("iron_pickaxe", 64)):
            with self.subTest(pick=pick, cap=cap):
                world, ex, state = self._sealed_room(
                    items={pick: 1, "cobblestone": cap - 2, "cobbled_deepslate": 1},
                )
                planner = RulePlanner(target_goal="mine_stone")
                mine = planner.choose(state).skill
                self.assertEqual(mine.name, "mine_stone")
                drive(mine, ex, state)
                self.assertEqual(len(world.dug), 1)
                self.assertEqual(state.count("cobblestone") + state.count("cobbled_deepslate"), cap)
                expected = "night_shelter" if pick == "wooden_pickaxe" else "night_shelter_descent"
                self.assertEqual(planner.choose(state).skill.name, expected)

    def test_pending_local_furnace_lease_defers_mining_not_static_work(self) -> None:
        furnace = (0, 65, -1)
        world, _, state = self._sealed_room(
            items={"stone_pickaxe": 1, "cobblestone": 12},
            stations={"crafting_table": (1, 64, 0), "furnace": furnace},
        )
        planner = RulePlanner()
        self.assertEqual(planner.choose(state).skill.name, "mine_stone")
        book = lease_book_for(state)
        book.register_lease(
            furnace, input_item="raw_iron", count=1, consumer="smelt_shelter_iron",
            ready_at=time.monotonic() + 600.0,
        )
        world.items["stick"] = 1
        state.set_inventory(world.inventory())
        craft = planner.choose(state).skill
        self.assertEqual((craft.name, craft.args["item"]), ("craft_gear", "stone_sword"))

        del world.items["stick"]
        state.set_inventory(world.inventory())
        self.assertEqual(planner.choose(state).skill.name, "night_shelter")
        book.complete_lease(furnace)
        self.assertEqual(planner.choose(state).skill.name, "mine_stone")


if __name__ == "__main__":
    unittest.main()
