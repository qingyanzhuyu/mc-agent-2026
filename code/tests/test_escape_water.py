"""水体/岩浆/着火/避敌脱困原语单测（verified: offline）。

动作原语经 `skills.testing.drive()` 驱动，校验一步至多一次阻塞动作、实际登岸、
软顶/实心顶板脱困与安全抢占透传。另覆盖上浮后置验收及规划派发。
"""
from __future__ import annotations

import math
import time
import unittest
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, PlanDecision, _is_urgent_escape_hazard
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.escape import (
    _escape_covered_water, _flee_hostile, _memo_land_bearing, _observed_roof, _open_water_heading,
    _open_water_search, _solid_overhead, escape_hazard_step, escape_water_to_shore,
    open_water_surface_cooling,
)
from mcagent.skills.nav_control import control_surface_jump
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import CountingExecutor, GridWorld, drive
from mcagent.skills.voxel_cache import get_block_snapshot, reset_all_voxel_caches, voxel_cache_for
from mcagent.skills.world_memo import memo_for


class EscapeWorld(GridWorld):
    """支持流体/着火状态、`control`/`use_item`/`find_blocks` 与回调钩子的离线测试世界。"""

    def __init__(
        self,
        pos=(0.5, 64.0, 0.5),
        blocks: Optional[dict] = None,
        items: Optional[dict] = None,
        *,
        in_water: bool = False,
        submerged: bool = False,
        on_fire: bool = False,
        in_lava: bool = False,
        held: Optional[dict] = None,
        nearest_hostile: Optional[dict] = None,
    ):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st.update({
            "in_water": in_water,
            "submerged": submerged,
            "on_fire": on_fire,
            "in_lava": in_lava,
            "held": held,
            "nearest_hostile": nearest_hostile,
        })
        self.move_requests: list[dict] = []
        self.control_requests: list[dict] = []
        self.find_blocks_reply: Optional[dict] = None
        self.on_move: Optional[Callable[[list[float]], None]] = None
        self.on_equip: Optional[Callable[[], None]] = None
        self.on_dig: Optional[Callable[[list[int]], None]] = None
        self.on_place: Optional[Callable[[str, list[int]], None]] = None
        self.on_use_item: Optional[Callable[[str], None]] = None
        self.on_control: Optional[Callable[[dict], None]] = None
        self.uncached_blocks: list[tuple[int, int, int]] = []

    def get_block(self, pos, *, use_cache=True) -> dict:
        key = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        if not use_cache:
            self.uncached_blocks.append(key)
        raw = self.blocks.get(key, "air")
        if raw is None:
            raise ApiError("not_loaded", "unknown fixture block")
        return dict(raw) if isinstance(raw, dict) else {"name": raw}

    def equip(self, item, slot="hand", *, stop_on=None) -> dict:
        res = super().equip(item, slot=slot, stop_on=stop_on)
        self.st["held"] = {"name": item, "count": self.items.get(item, 1)}
        if self.on_equip is not None:
            self.on_equip()
        return res

    def dig(self, pos, collect=True, *, tool=None, stop_on=None) -> dict:
        key = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        res = super().dig(key, collect=collect, stop_on=stop_on)
        if self.on_dig is not None:
            self.on_dig(list(key))
        return res

    def place(self, item, pos=None, *, stop_on=None) -> dict:
        key = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        res = super().place(item, pos=list(key), stop_on=stop_on)
        if self.on_place is not None:
            self.on_place(item, list(key))
        return res

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None) -> dict:
        self.move_requests.append({"pos": list(pos) if pos is not None else None, "rng": rng, "timeout": timeout})
        dest = [float(v) for v in pos] if pos is not None else [
            float(x), float(self.st["pos"][1] if y is None else y), float(z)
        ]
        if self.on_move is not None:
            self.on_move(dest)
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None) -> dict:
        self.calls.append(("use_item", {"item": item, "target": target}))
        self._need(item)
        if self.on_use_item is not None:
            self.on_use_item(item)
        return {"used": item}

    def control(self, **keys) -> dict:
        self.calls.append(("control", dict(keys)))
        self.control_requests.append(dict(keys))
        if self.on_control is not None:
            self.on_control(dict(keys))
        return {"ok": True, **keys}

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None) -> dict:
        self.calls.append(("find_blocks", {"types": types, "radius": radius, "limit": limit}))
        if self.find_blocks_reply is not None:
            return self.find_blocks_reply
        return {"blocks": []}


def _drive_result(flow, ex: CountingExecutor) -> tuple[bool, list[Optional[dict]]]:
    """通过 skills.testing.drive() 跑完生成器并捕获最终布尔返回值，同时校验每步至多 1 个阻塞动作。"""
    box: dict[str, Any] = {}

    def _wrapper():
        box["ret"] = yield from flow

    steps = drive(_wrapper(), ex)
    return bool(box.get("ret")), steps


def _swim_one_block(world: EscapeWorld, req: dict) -> None:
    x, y, z = world.st["pos"]
    yaw = req["yaw"]
    world.st["pos"] = [x - math.sin(yaw), y, z - math.cos(yaw)]


def _basin_blocks(fx: int = 0, fy: int = 64, fz: int = 0, *, depth: int = 1, radius: int = 1) -> dict:
    """构造无干岸的封闭水盆：水体被高墙围住，仅保留池底与池水。"""
    blocks: dict[tuple[int, int, int], str] = {}
    for x in range(fx - radius - 1, fx + radius + 2):
        for z in range(fz - radius - 1, fz + radius + 2):
            blocks[(x, fy - 1, z)] = "stone"
            is_wall = abs(x - fx) > radius or abs(z - fz) > radius
            if is_wall:
                for y in range(fy, fy + depth + 3):
                    blocks[(x, y, z)] = "stone"
            else:
                for y in range(fy, fy + depth):
                    blocks[(x, y, z)] = "water"
    return blocks


_NO_COVERED_EXIT = "^上浮未完成：实心顶板下无已验证脱险路径$"


def _covered_basin(roof="stone", *, open_above=False) -> dict:
    blocks = _basin_blocks(depth=2, radius=0)
    blocks[(0, 66, 0)] = roof
    blocks[(0, 67, 0)] = "air" if open_above else "stone"
    blocks[(0, 68, 0)] = "air"
    return blocks


def _deep_covered_basin() -> dict:
    blocks = _basin_blocks(0, 57, 0, depth=6, radius=2)
    blocks.update({(x, 63, z): "stone" for x in range(-1, 2) for z in range(-1, 2)})
    return blocks


def _floating_ocean_blocks() -> dict:
    blocks = {(x, y, z): "water" for x in range(-8, 9) for z in range(-18, 18) for y in range(56, 63)}
    blocks.update({(x, 63, z): "stone" for x in (-1, 0, 1) for z in (-1, 0, 1)})
    return blocks


def _low_east_shore(blocks: dict) -> None:
    # 水道下沉一格后才接到 y=62 干岸；初始脚底 y=64 的普通探岸最低只查 y=63。
    blocks.update({(1, y, 0): "water" for y in range(63, 66)})
    blocks[(1, 62, 0)] = "stone"
    blocks.update({(2, y, 0): "air" for y in range(62, 66)})
    blocks[(2, 61, 0)] = "stone"
    blocks[(2, 66, 0)] = "stone"
    blocks[(2, 67, 0)] = "stone"
    blocks.update({(3, y, 0): "stone" for y in range(61, 68)})


def _normal_shore(blocks: dict) -> None:
    blocks[(0, 63, -3)] = "stone"
    blocks[(0, 64, -3)] = blocks[(0, 65, -3)] = "air"


def _unreachable_shore(_dest) -> None:
    raise ApiError("path_not_found", "blocked")


def _flooded_tunnel_pocket() -> EscapeWorld:
    blocks = _basin_blocks(0, 51, 0, radius=0)
    # A one-block-deep film arrives from a falling column. The dry chamber
    # behind the wall has a safe floor but no path from the flooded stance.
    blocks.update({
        (0, 51, 0): {"name": "water", "properties": {"level": 1}},
        (0, 53, 0): "diorite",
        (0, 51, -1): {"name": "water", "properties": {"level": 8}},
        (0, 52, -1): {"name": "water", "properties": {"level": "8"}},
        (0, 53, -1): {"name": "water", "properties": {"level": 1}},
        (0, 50, -2): "stone",
        (0, 51, -2): "cobblestone",
        (0, 53, -2): "diorite",
        (0, 50, -3): "stone",
        (-1, 52, -1): "air",
        (-1, 53, -1): "stone",
        (1, 52, -1): "cobblestone",
        (1, 53, -1): "water",
    })
    world = EscapeWorld(pos=(0.7, 51, 0.7), blocks=blocks, items={"cobblestone": 3},
                        in_water=True, nearest_hostile={"id": 1, "name": "skeleton", "dist": 10.6})
    world.on_move = _unreachable_shore
    return world


def _river_bank_world() -> EscapeWorld:
    x, z = -25598, 15390
    blocks = {(x, y, z): name for y, name in enumerate(("water", "water", "air", "air"), start=59)}
    blocks.update({(x, y, z + 1): "dirt" for y in range(59, 63)})
    world = EscapeWorld(pos=(-25597.4, 59.2, 15390.7), blocks=blocks, in_water=True, submerged=True)
    world.st.update(on_ground=False, oxygen=4)
    return world


class TestEscapeWater(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_voxel_caches()

    def tearDown(self) -> None:
        reset_all_voxel_caches()

    def test_failed_shore_path_drains_single_falling_inlet_above_headroom(self) -> None:
        world = _flooded_tunnel_pocket()
        ex, state = world.session()

        def water_update(_seconds: float) -> None:
            if world.blocks[(0, 53, -1)] == "cobblestone":
                for cell in ((0, 51, 0), (0, 51, -1), (0, 52, -1)):
                    world.blocks[cell] = "air"
                world.st["in_water"] = False

        skill = EmergencyEscape(intent="surface")
        with patch("mcagent.skills.escape.time.sleep", side_effect=water_update):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["move_to", "place"])
        self.assertEqual(world.blocks[(0, 53, -1)], "cobblestone")
        self.assertEqual(skill.verify_done(state), "")

    def test_inlet_plug_without_confirmed_drain_is_not_escape(self) -> None:
        world = _flooded_tunnel_pocket()
        ex, state = world.session()
        with patch("mcagent.skills.escape.time.sleep"), self.assertRaisesRegex(Replan, "仍处于水中"):
            drive(EmergencyEscape(intent="surface"), ex, state)
        self.assertEqual(ex.acts, ["move_to", "place"])

    def test_inlet_plug_requires_proof_of_a_single_drainable_feed(self) -> None:
        for cell, block in (
            ((0, 51, 0), {"name": "water", "properties": {"level": 0}}),
            ((0, 51, -1), None),
            ((1, 52, -1), "water"),
            ((0, 50, 0), "lava"),
        ):
            with self.subTest(cell=cell, block=block):
                world = _flooded_tunnel_pocket()
                world.blocks[cell] = block
                ex, state = world.session()
                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)
                self.assertFalse(ok)
                self.assertNotIn("place", ex.acts)

    def test_trident_flee_turns_to_a_dry_neighbor_on_three_by_three_platform(self) -> None:
        blocks = {
            (x, y, z): "stone" if abs(x) <= 1 and abs(z) <= 1 else "water"
            for x in range(-20, 21) for z in range(-20, 21) for y in (62, 63)
        }
        hostile = {"id": 1, "name": "drowned", "pos": [-3.5, 63, 0.5], "dist": 5.1}
        world = EscapeWorld(pos=(1.5, 64, 0.5), blocks=blocks, nearest_hostile=hostile)
        ex, state = world.session()
        state.last_hurt_at = time.monotonic()
        state.last_hurt_info = {"source": "trident", "source_entity": hostile}

        def observe_retreat(dest):
            x, y, z = map(math.floor, dest)
            self.assertEqual(blocks.get((x, y - 1, z)), "stone", f"wet flee target: {dest}")
            self.assertEqual(x, 1)  # From the east edge, retreat sideways, not west towards the drowned.
            self.assertEqual(abs(z), 1)
            world.st["nearest_hostile"] = None

        world.on_move = observe_retreat
        ok, _ = _drive_result(_flee_hostile(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual(len(world.move_requests), 1)
        self.assertLess(world.move_requests[0]["rng"], 1)

    def test_flee_guards_in_place_when_shielded_threat_is_outside_five_blocks(self) -> None:
        blocks = {
            (x, y, z): "water"
            for x in range(-20, 21) for z in range(-20, 21) for y in (62, 63)
        }
        blocks.update({(0, 63, 0): "stone", (2, 63, 0): "stone"})
        hostile = {"id": 1, "name": "drowned", "pos": [-4.5, 63, 0.5], "dist": 5.1}
        world = EscapeWorld(blocks=blocks, nearest_hostile=hostile)
        world.st["offhand"] = {"name": "shield", "count": 1}

        def observe_guard(req):
            self.assertTrue(world.st["blocking"])
            self.assertFalse(any(req.get(key) for key in ("forward", "back", "left", "right", "jump")))

        world.on_control = observe_guard
        ex, state = world.session()
        ok, _ = _drive_result(_flee_hostile(ex, state), ex)

        self.assertFalse(ok)
        self.assertEqual(world.move_requests, [])
        self.assertEqual(len(world.control_requests), 1)
        self.assertFalse(world.st["blocking"])

    def test_isolated_water_platform_flees_zombie_with_no_dry_neighbor(self) -> None:
        for distance, shield in ((8.9, False), (4.7, False), (4.7, True)):
            with self.subTest(distance=distance, shield=shield):
                blocks = {(x, y, z): "water" for x in range(-12, 15) for z in range(-12, 13)
                          for y in range(60, 63)}
                blocks[0, 62, 0] = "dirt"
                origin = (0.5, 63.0, 0.5)
                zombie = {"id": 7, "name": "zombie", "pos": [origin[0] - distance, 63.0, 0.5],
                          "dist": distance}
                world = EscapeWorld(pos=origin, blocks=blocks, nearest_hostile=zombie)
                world.st["health"] = 1.0
                if shield:
                    world.st["offhand"] = {"name": "shield", "count": 1}

                def swim(req):
                    self.assertTrue(req.get("forward"), "standing guard cannot escape the platform")
                    x, _, z = world.st["pos"]
                    yaw = req["yaw"]
                    pos = [x - 2.4 * math.sin(yaw), 62.6, z - 2.4 * math.cos(yaw)]
                    self.assertGreater(pos[0], x, "swim away from the zombie")
                    self.assertEqual(blocks.get(tuple(map(math.floor, pos))), "water")
                    world.st.update(pos=pos, in_water=True, on_ground=False,
                                    nearest_hostile={**zombie, "dist": math.dist(pos, zombie["pos"])})

                world.on_control = swim
                ex, state = world.session()
                ok, _ = _drive_result(_flee_hostile(ex, state), ex)

                self.assertTrue(ok)
                self.assertGreaterEqual(math.hypot(world.st["pos"][0] - origin[0],
                                                   world.st["pos"][2] - origin[2]), 0.35)
                self.assertGreaterEqual(world.st["nearest_hostile"]["dist"], 9.0)
                self.assertTrue(world.st["in_water"])
                self.assertEqual(world.move_requests, [])

    def test_isolated_water_platform_rejects_unverified_swim_corridors(self) -> None:
        for hazard in ("lava", None, "air", "stone"):
            with self.subTest(hazard=hazard):
                blocks = {(x, y, z): "water" for x in range(-12, 15) for z in range(-12, 13)
                          for y in range(60, 63)}
                blocks[0, 62, 0] = "dirt"
                blocks.update({(2, y, z): hazard for y in range(59, 66) for z in range(-12, 13)})
                world = EscapeWorld(pos=(0.5, 63, 0.5), blocks=blocks, nearest_hostile={
                    "id": 7, "name": "zombie", "pos": [-4.2, 63.0, 0.5], "dist": 4.7,
                })
                world.st["health"] = 1.0
                ex, state = world.session()

                ok, _ = _drive_result(_flee_hostile(ex, state), ex)

                self.assertFalse(ok)
                self.assertEqual(world.move_requests, [])
                self.assertEqual(world.control_requests, [])

    def test_isolated_water_platform_uses_one_block_if_it_clears_melee_height(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-12, 15) for z in range(-12, 13)
                  for y in range(60, 63)}
        blocks[0, 62, 0] = "dirt"
        world = EscapeWorld(pos=(0.5, 63, 0.5), blocks=blocks, items={"dirt": 1}, nearest_hostile={
            "id": 7, "name": "zombie", "pos": [-4.0, 61.0, 0.5], "dist": math.hypot(4.5, 2),
        })
        world.st["health"] = 1.0
        ex, state = world.session()
        original_posture = world.posture

        def jump_and_land(*args, **kwargs):
            res = original_posture(*args, **kwargs)
            if kwargs.get("jump") is True:
                world.st.update(pos=[0.5, 64.0, 0.5], on_ground=False)
            elif kwargs.get("jump") is False:
                top = 64.0 if world.blocks.get((0, 63, 0)) == "dirt" else 63.0
                world.st.update(pos=[0.5, top, 0.5], on_ground=True)
            return res

        with patch.object(world, "posture", side_effect=jump_and_land):
            ok, _ = _drive_result(_flee_hostile(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual(world.blocks.get((0, 63, 0)), "dirt")
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
        self.assertFalse(world.st["jumping"])
        self.assertEqual(world.control_requests, [])
        self.assertEqual(world.move_requests, [])

    def test_already_dry_returns_true_with_zero_actions(self) -> None:
        world = EscapeWorld(blocks={(0, 63, 0): "stone"})
        ex, state = world.session()

        ok, steps = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual(steps, [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.calls, [])

    def test_shallow_surface_jumps_toward_the_north_bank_before_rising(self) -> None:
        for run in (control_surface_jump, escape_water_to_shore,
                    lambda ex, state: EmergencyEscape(intent="surface").run(ex, state)):
            with self.subTest(run=run):
                world = EscapeWorld(blocks={
                    (0, 63, 0): "stone", (0, 64, 0): "water",
                    (0, 64, -1): "grass_block", (0, 65, -1): "short_grass",
                }, in_water=True)

                def land(req):
                    if req.get("forward") and req.get("jump") and math.isclose(req["yaw"], 0.0):
                        world.st.update(pos=[0.5, 65.0, -0.5], in_water=False, on_ground=True)

                world.on_control = land
                ex, state = world.session()
                self.assertTrue(_drive_result(run(ex, state), ex)[0])
                presses = [req for req in world.control_requests if req.get("jump")]
                self.assertEqual(len(presses), 1)
                self.assertTrue(presses[0]["forward"])
                self.assertAlmostEqual(presses[0]["yaw"], 0.0)
                self.assertTrue(400 <= presses[0]["ms"] <= 600)
                self.assertEqual(world.move_requests, [])

    def test_shallow_two_block_walls_use_one_placed_step(self) -> None:
        blocks = {(0, 63, 0): "stone", (0, 64, 0): "water"}
        blocks.update({(x, y, z): "stone" for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
                       for y in (64, 65)})
        blocks.update({(x, 65, 0): "stone" for x in (2, 3)})
        world = EscapeWorld(blocks=blocks, items={"cobblestone": 1}, in_water=True)

        def control(req):
            if req.get("jump") and not req.get("forward"):
                # As in the tape, the vertical takeoff clears the top of the water cell.
                world.st.update(pos=[0.5, 65.39, 0.5], in_water=False, on_ground=False)
            elif req.get("jump"):
                self.assertEqual(world.blocks[(0, 64, 0)], "cobblestone")
                x, z = round(-math.sin(req["yaw"])), round(-math.cos(req["yaw"]))
                self.assertEqual(world.blocks[x, 65, z], "stone")
                world.st.update(pos=[x + 0.5, 66.0, z + 0.5], on_ground=True)

        world.on_control = control
        world.on_place = lambda *_: world.st.update(pos=[0.5, 65.0, 0.5], on_ground=True)
        ex, state = world.session()
        self.assertTrue(_drive_result(EmergencyEscape(intent="surface").run(ex, state), ex)[0])
        self.assertIn(("place", {"item": "cobblestone", "pos": [0, 64, 0]}), world.calls)
        self.assertEqual(state.pos[1], 66.0)

    def test_same_shallow_cell_switches_to_nearest_dry_move_after_two_misses(self) -> None:
        world = EscapeWorld(blocks={
            (0, 63, 0): "stone", (0, 64, 0): "water",
            (0, 64, -1): "grass_block", (3, 63, 0): "stone",
        }, in_water=True)

        def bounce(req):
            if req.get("jump"):
                world.st.update(pos=[0.5, 65.39, 0.5], in_water=False, on_ground=False)

        world.on_control = bounce
        world.on_move = _unreachable_shore
        ex, state = world.session()
        for _ in range(2):
            with self.assertRaisesRegex(Replan, "登岸未完成：未确认干地落脚"):
                _drive_result(EmergencyEscape(intent="surface").run(ex, state), ex)
            world.st.update(pos=[0.5, 64.0, 0.5], in_water=True, on_ground=True)
            state.set_status(world.status())
        self.assertEqual(len([req for req in world.control_requests if req.get("jump")]), 2)
        self.assertEqual(world.move_requests, [])
        # 第三次：同格已失手两次，先改走最近的干地（C-1598）；走不通时 C-1630 的浅水解困再短控跳一次
        with self.assertRaisesRegex(Replan, "登岸未完成：未确认干地落脚"):
            _drive_result(EmergencyEscape(intent="surface").run(ex, state), ex)
        self.assertEqual([(req["pos"], req["rng"]) for req in world.move_requests], [([0.5, 65.0, -0.5], 1)])
        self.assertEqual(len([req for req in world.control_requests if req.get("jump")]), 3)
        world.st.update(pos=[0.5, 64.0, 0.5], in_water=True, on_ground=True)
        state.set_status(world.status())

        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        self.assertTrue(_drive_result(EmergencyEscape(intent="surface").run(ex, state), ex)[0])
        self.assertEqual(world.move_requests[-1]["pos"], [3.5, 64.0, 0.5])

    def test_surface_jump_at_full_bank_tangent_sends_pure_jump(self) -> None:
        world = _river_bank_world()

        def rise(req):
            if req.get("jump"):
                self.assertFalse(any(req.get(key) for key in ("forward", "back", "left", "right")))
                world.st.update(pos=[-25597.4, 60.2, 15390.7], submerged=False)

        world.on_control = rise
        ex, state = world.session()

        progressed, _ = _drive_result(control_surface_jump(ex, state), ex)

        self.assertTrue(progressed)
        self.assertFalse(state.snapshot()["submerged"])

    def test_surface_jump_refuses_overhang_unknown_cell_and_body_overlap(self) -> None:
        for case, changed, z in (
            ("center roof", {(-25598, 61, 15390): "stone"}, 15390.7),
            ("side overhang", {(-25598, 59, 15391): "water", (-25598, 60, 15391): "water"}, 15390.7),
            ("unknown bank", {(-25598, 62, 15391): None}, 15390.7),
            ("body overlap", {}, 15390.71),
        ):
            with self.subTest(case=case):
                world = _river_bank_world()
                world.blocks.update(changed)
                world.st["pos"][2] = z
                ex, state = world.session()

                _drive_result(control_surface_jump(ex, state), ex)

                self.assertEqual(world.control_requests, [])

    def test_surface_jump_budget_is_spent_on_a_press_not_on_a_blocked_guard(self) -> None:
        for blocked in (True, False):
            with self.subTest(blocked=blocked):
                blocks = {(0, 64, 0): "water", (0, 65, 0): "water", (0, 65, -2): "stone"}
                if blocked:
                    blocks[(0, 66, 1)] = None  # Unobserved; blocks a jump but does not prove a roof.
                world = EscapeWorld(pos=(0.5, 64.2, 0.7), blocks=blocks, in_water=True, submerged=True)
                world.st["on_ground"] = False

                def recenter(dest):
                    world.st["pos"] = [0.5, 64.2, 0.5]
                    _unreachable_shore(dest)

                world.on_move = recenter
                ex, state = world.session()

                _, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)

                # The failed approach shifts the footprint away from the unknown cell.
                # An actual pulse that gained no height consumes the attempt.
                actions = [s["op"] for s in steps if s and (s["op"] == "move_to" or s.get("jump"))]
                self.assertEqual(actions, ["move_to", "control"] if blocked else ["control", "move_to"])

    def test_submerged_under_two_dirt_layers_breaks_one_per_yield_and_surfaces(self) -> None:
        # 脚底 y=62，头 y=63 为水，y=64、y=65 为两层泥土，y=66 为空气；四面石墙围死仅能破顶
        blocks = _basin_blocks(0, 62, 0, depth=2, radius=0)
        blocks[(0, 64, 0)] = "dirt"
        blocks[(0, 65, 0)] = "dirt"
        blocks[(0, 66, 0)] = "air"
        # 在墙顶外侧 (1, 66, 0) 留一格安全干岸，破开 2 层泥土后上浮再走上岸
        blocks[(1, 65, 0)] = "stone"
        blocks[(1, 66, 0)] = "air"
        blocks[(1, 67, 0)] = "air"

        world = EscapeWorld(pos=(0.5, 62.0, 0.5), blocks=blocks, in_water=True, submerged=True)

        def on_control(req: dict) -> None:
            # 破开泥土后上浮一步到水面，使 (1, 66, 0) 落入 dy in (0, 1, 2, -1) 可及范围
            if req.get("jump"):
                world.st["pos"] = [0.5, 64.0, 0.5]
                world.st["submerged"] = False

        def on_move(dest: list[float]) -> None:
            if dest[1] >= 66.0:
                world.st["in_water"] = False
                world.st["submerged"] = False

        world.on_control = on_control
        world.on_move = on_move
        ex, state = world.session()

        with patch.object(ex, "dig", wraps=ex.dig) as dig:
            ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=6), ex)

        self.assertTrue(ok)
        dig_steps = [s for s in steps if s and s["op"] == "dig"]
        self.assertEqual([s["pos"] for s in dig_steps], [[0, 64, 0], [0, 65, 0]])
        self.assertEqual(ex.acts[:2], ["dig", "dig"])
        self.assertEqual(dig.call_count, 2)
        for args, kwargs in dig.call_args_list:
            self.assertEqual(kwargs, {"collect": False, "stop_on": ("death",), "retries": 0}, args)

    def test_submerged_soft_roof_with_blocked_eye_ray_is_not_dug(self) -> None:
        # The center of the lower layer is close, but the eye ray starts in the upper layer.
        blocks = _basin_blocks(0, 62, 0, depth=1, radius=0)
        roof = (0, 63, 0)
        blocks[roof] = blocks[0, 64, 0] = "dirt"
        world = EscapeWorld(pos=(0.5, 62.6, 0.5), blocks=blocks, in_water=True, submerged=True)
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
            _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.blocks[roof], "dirt")

    def test_submerged_near_drowned_prefers_a_verified_swim_to_unsupported_dig(self) -> None:
        for has_exit in (True, False):
            with self.subTest(has_exit=has_exit):
                blocks = _basin_blocks(0, 61, 0, depth=5, radius=int(has_exit))
                roof = (0, 66, 0)
                blocks[roof] = "dirt"
                world = EscapeWorld(
                    blocks=blocks, in_water=True, submerged=True,
                    nearest_hostile={"name": "drowned", "dist": 3.5, "pos": [-3, 64, 0.5]},
                )
                world.st["on_ground"] = False

                def swim(req: dict) -> None:
                    if req.get("forward"):
                        _swim_one_block(world, req)
                    elif req.get("jump"):
                        x, y, z = world.st["pos"]
                        world.st.update(pos=[x, y + 1, z], submerged=False)

                world.on_control = swim
                ex, state = world.session()

                _drive_result(escape_water_to_shore(ex, state, max_steps=2 if has_exit else 1), ex)

                if has_exit:
                    self.assertEqual(ex.acts, ["control", "control"])
                    self.assertFalse(state.st["submerged"])
                    self.assertEqual(world.blocks[roof], "dirt")
                else:
                    self.assertEqual(ex.acts, ["dig"])
                    self.assertNotIn(roof, world.blocks)

    def test_solid_roof_without_verified_opening_never_blind_swims(self) -> None:
        for roof_case in (
            {(0, 64, 0): "stone", (0, 65, 0): "air"},
            {(0, 64, 0): "bedrock", (0, 65, 0): "air"},
            {(0, 64, 0): "dirt", (0, 65, 0): "water"},
            {(0, 64, 0): "dirt", (0, 65, 0): "stone", (0, 66, 0): "air"},
        ):
            with self.subTest(roof_case=roof_case):
                blocks = _basin_blocks(0, 62, 0, depth=2, radius=0)
                blocks.update(roof_case)
                world = EscapeWorld(pos=(0.5, 62.0, 0.5), blocks=blocks, in_water=True, submerged=True)
                ex, state = world.session()

                with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                    _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)
                self.assertEqual(ex.acts, [])

    def test_overhead_uses_footprint_and_prefers_the_lower_neighbor(self) -> None:
        feet = (-5113, 61, 25607)
        x, y, z = feet
        roof = (x + 1, y + 2, z + 1)
        world = EscapeWorld(blocks={roof: "stone"})
        centered = [-5112.5, 61.2, 25607.5]
        at_corner = [-5112.2, 61.2, 25607.8]
        self.assertIsNone(_solid_overhead(world.get_block, feet, pos=centered))
        self.assertEqual(_solid_overhead(world.get_block, feet, pos=at_corner), roof)
        world.blocks[x, y + 4, z] = "stone"
        self.assertEqual(_solid_overhead(world.get_block, feet, pos=at_corner), roof)

    def test_submerged_under_side_overhang_recenters_before_jump(self) -> None:
        x, y, z = -5113, 61, 25607
        blocks = _basin_blocks(x, y, z, depth=2)
        blocks[x + 1, y + 2, z] = "stone"
        world = EscapeWorld(pos=(x + 0.8, y + 0.2, z + 0.5), blocks=blocks, in_water=True, submerged=True)

        def swim(req):
            if req.get("jump"):
                self.assertFalse(req.get("forward"))
                self.assertEqual(world.st["pos"], [x + 0.5, y + 0.2, z + 0.5])
                world.st.update(pos=[x + 0.5, y + 1, z + 0.5], submerged=False)
            elif req.get("forward"):
                self.assertAlmostEqual(req["yaw"], math.pi / 2)
                self.assertLessEqual(req["ms"], 200)
                world.st["pos"] = [x + 0.5, y + 0.2, z + 0.5]

        world.on_control = swim
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        drive(skill, ex, state)

        self.assertEqual(ex.acts[:2], ["control", "control"])
        self.assertEqual(skill.verify_done(state), "")

    def test_overhang_does_not_jump_after_stalled_recenter_or_resealed_shaft(self) -> None:
        for recentered in (False, True):
            with self.subTest(recentered=recentered):
                blocks = _basin_blocks(depth=2, radius=0)
                blocks[1, 64, 0] = blocks[1, 65, 0] = "water"
                world = EscapeWorld(pos=(0.8, 64.2, 0.5), blocks=blocks, in_water=True, submerged=True)

                def swim(req):
                    self.assertTrue(req.get("forward"))
                    self.assertFalse(req.get("jump"))
                    if recentered:
                        world.st["pos"] = [0.5, 64.2, 0.5]
                        world.blocks[0, 66, 0] = "stone"

                world.on_control = swim
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                    _drive_result(escape_water_to_shore(ex, state), ex)
                self.assertEqual(ex.acts, ["control"])

    def test_first_shore_failure_switches_to_connected_lower_shore(self) -> None:
        blocks = _covered_basin()
        _low_east_shore(blocks)
        _normal_shore(blocks)
        blocks[(0, 63, 3)] = "stone"  # a second ordinary candidate must not win
        world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)
        world.on_move = _unreachable_shore

        def observe_pulse(req):
            self.assertAlmostEqual(req["yaw"], -math.pi / 2)
            self.assertTrue(req["forward"])
            self.assertFalse(req.get("jump", False))
            self.assertLessEqual(req["ms"], 600)
            if len(world.control_requests) == 1:
                world.st["pos"] = [1.5, 63.0, 0.5]
            else:
                world.st.update(pos=[2.5, 62.0, 0.5], in_water=False, submerged=False)

        world.on_control = observe_pulse
        ex, state = world.session()
        ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["move_to", "control", "control"])
        self.assertEqual(steps[0]["error_code"], "path_not_found")

    def test_submerged_mine_stairs_surface_before_climbing_without_blocking_tread(self) -> None:
        # Feet have slipped just below y=61. The only route west crosses the
        # flooded tread before reaching dry ground at y=62.
        blocks = _basin_blocks(0, 60, 0, depth=3, radius=0)
        blocks.update({(-1, y, 0): name for y, name in enumerate(
            ("stone", "water", "water", "air", "air"), start=60,
        )})
        blocks[(-2, 61, 0)] = "stone"
        world = EscapeWorld(pos=(0.5, 60.9, 0.5), blocks=blocks, items={"dirt": 4},
                            in_water=True, submerged=True)

        def lift(req):
            if req.get("jump") and not req.get("forward"):
                world.st.update(pos=[0.5, 61.2, 0.5])

        def climb(dest):
            if world.st["pos"][1] < 61 or any(world.blocks[(-1, y, 0)] != "water" for y in (61, 62)):
                raise ApiError("path_not_found", "flooded stair is blocked")
            self.assertEqual(dest, [-1.5, 62.0, 0.5])
            world.st.update(in_water=False, submerged=False, on_ground=True)

        world.on_control, world.on_move = lift, climb
        ex, state = world.session()
        ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertNotIn("place", ex.acts)
        self.assertTrue(ok)
        self.assertEqual(state.pos, [-1.5, 62.0, 0.5])

    def test_submerged_under_roof_uses_water_corridor_before_unclimbable_shore(self) -> None:
        blocks = _covered_basin()
        _low_east_shore(blocks)
        blocks[(0, 65, -2)] = "stone"  # Scanned dry ledge at y=66, two blocks above the bot.
        world = EscapeWorld(blocks=blocks, items={"dirt": 4}, in_water=True, submerged=True)
        world.on_move = _unreachable_shore

        def swim(req):
            self.assertTrue(req["forward"])
            self.assertAlmostEqual(req["yaw"], -math.pi / 2)
            if world.st["pos"][0] < 1:
                self.assertEqual(world.blocks[(1, 64, 0)], "water")
                world.st["pos"] = [1.5, 63.0, 0.5]
            else:
                world.st.update(pos=[2.5, 62.0, 0.5], in_water=False, submerged=False, on_ground=True)

        world.on_control = swim
        ex, state = world.session()
        ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)

        self.assertNotIn("place", ex.acts)
        self.assertTrue(ok)
        self.assertEqual(state.pos, [2.5, 62.0, 0.5])

    def test_submerged_under_deep_water_roof_swims_out_then_surfaces(self) -> None:
        world = EscapeWorld(pos=(0.5, 61.1, 0.5), blocks=_deep_covered_basin(), in_water=True, submerged=True)

        def swim(req):
            if req.get("jump"):
                self.assertFalse(req.get("forward", False))
                x, y, z = world.st["pos"]
                self.assertEqual(max(abs(math.floor(x)), abs(math.floor(z))), 2)
                self.assertEqual(y, 61.1)
                world.st.update(pos=[x, y + 1, z], submerged=False)
            else:
                self.assertTrue(req["forward"])
                _swim_one_block(world, req)

        world.on_control = swim
        ex, state = world.session()
        landed, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertEqual(ex.acts, ["control", "control", "control"])
        self.assertFalse(state.st["submerged"])
        self.assertTrue(state.st["in_water"])
        self.assertFalse(landed)  # Surfacing has not put the bot on dry land.

    def test_surface_swims_six_blocks_past_overhang(self) -> None:
        blocks = _basin_blocks(0, 64, 0, depth=2, radius=7)
        blocks.update({(x, 66, z): "bedrock" for x in range(-7, 8) for z in range(-7, 8)})
        del blocks[(6, 66, 0)]
        world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)

        def swim(req):
            if req.get("jump"):
                self.assertEqual(world.st["pos"][:3:2], [6.5, 0.5])
                world.st.update(pos=[6.5, 65.0, 0.5], submerged=False)
            else:
                self.assertTrue(req.get("forward"))
                _swim_one_block(world, req)

        world.on_control = swim
        world.on_move = _unreachable_shore
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        drive(skill, ex, state)

        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts[:7], ["control"] * 7)

    def test_surface_dives_two_cells_under_lip_before_crossing(self) -> None:
        blocks = _basin_blocks(0, 59, 0, depth=7, radius=2)
        for x in range(-2, 3):
            for z in range(-2, 3):
                blocks[(x, 66, z)] = "bedrock"
                if (x, z) not in ((0, 0), (2, 0)):
                    blocks[(x, 64, z)] = blocks[(x, 65, z)] = "bedrock"
        del blocks[(2, 66, 0)]
        world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)
        world.st["on_ground"] = False
        route = iter([(0.5, 63), (0.5, 62), (1.5, 62), (2.5, 62),
                      (2.5, 63), (2.5, 64), (2.5, 65)])

        def swim(req):
            x, y, _ = world.st["pos"]
            nx, ny = next(route)
            self.assertEqual(bool(req.get("sneak")), ny < y)
            self.assertEqual(bool(req.get("forward")), nx != x)
            self.assertEqual(bool(req.get("jump")), ny > y)
            if nx != x:
                self.assertAlmostEqual(req["yaw"], -math.pi / 2)
            world.st.update(pos=[nx, float(ny), 0.5], submerged=ny < 65)

        world.on_control = swim
        world.on_move = _unreachable_shore
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        drive(skill, ex, state)

        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts[:7], ["control"] * 7)

    def test_surface_reaches_air_four_treads_above_covered_water_floor(self) -> None:
        blocks = _basin_blocks(fy=58, depth=5, radius=0)
        for x in range(4):
            for y in range(57, 66):
                for z in (-1, 0, 1):
                    blocks[x, y, z] = "bedrock"
        # Low entry, then a riser and a second lateral transfer to the air pocket.
        water = {(x, y, 0) for x, heights in enumerate((range(58, 60), range(58, 62), range(60, 63)))
                 for y in heights}
        blocks.update(dict.fromkeys(water, "water"))
        blocks.update({(2, 63, 0): "air", (2, 64, 0): "air"})
        world = EscapeWorld(pos=(0.5, 58, 0.5), blocks=blocks, in_water=True, submerged=True)
        world.st.update(on_ground=False, oxygen=7)

        def swim(req):
            if req.get("jump"):
                world.st["pos"][1] += 1
            else:
                _swim_one_block(world, req)
            cell = tuple(map(math.floor, world.st["pos"]))
            self.assertIn(cell, water)
            if cell == (2, 62, 0):
                world.st.update(submerged=False, oxygen=20)

        world.on_control = swim
        world.on_move = _unreachable_shore
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        drive(skill, ex, state)

        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(tuple(map(math.floor, state.pos)), (2, 62, 0))
        self.assertEqual(ex.acts, ["control"] * 6)

    def test_covered_water_surfaces_before_feet_reach_upper_water_block(self) -> None:
        for surfaced_y, top, expected in ((61.8, "air", True), (61.3, "air", False), (61.8, None, False)):
            with self.subTest(surfaced_y=surfaced_y, top=top):
                blocks = _basin_blocks(fy=61, depth=2, radius=0)
                world = EscapeWorld(pos=(0.5, 61.1, 0.5), blocks=blocks, in_water=True, submerged=True)

                def ascend(req):
                    self.assertTrue(req.get("jump"))
                    world.st.update(pos=[0.5, surfaced_y, 0.5], submerged=False)
                    world.blocks[(0, 64, 0)] = top  # Post-action observation can lose the upper air cell.

                world.on_control = ascend
                ex, state = world.session()
                flow = _escape_covered_water(
                    ex, state, state.snapshot(), voxel_cache_for(state), "overworld", 2, False,
                    protected_steps=set(),
                )
                if expected:
                    drive(flow, ex)
                else:
                    with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                        drive(flow, ex)
                self.assertEqual(ex.acts, ["control"])

    def test_no_complete_route_probes_water_toward_overhead_clearance(self) -> None:
        blocks = _basin_blocks(depth=2, radius=1)
        for x in range(-1, 2):
            for z in range(-1, 2):
                blocks[(x, 66, z)] = blocks[(x, 67, z)] = "bedrock"
        del blocks[(-1, 66, 0)]  # Some open water overhead, but no certified breathing column.
        world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
            _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        req, = world.control_requests
        self.assertTrue(req.get("forward"))
        self.assertAlmostEqual(req["yaw"], math.pi / 2)
        self.assertLessEqual(req["ms"], 250)
        self.assertFalse(req.get("jump"))
        self.assertFalse(req.get("sneak"))

    def test_surface_resumes_ascent_after_probe_clears_roof(self) -> None:
        blocks = _basin_blocks(depth=2, radius=1)
        for x in range(-1, 2):
            for z in range(-1, 2):
                blocks[(x, 66, z)] = "bedrock"
        for y in range(66, 70):
            blocks[(0, y, 1)] = "water"  # The surface is above the covered route's ascent limit.
        world = EscapeWorld(pos=(0.7, 64, 0.0), blocks=blocks, in_water=True, submerged=True)

        def swim(req):
            if req.get("forward"):
                self.assertAlmostEqual(req["yaw"], math.atan2(0.2, -1.5))
                world.st["pos"] = [0.5, 64.0, 1.5]
            elif req.get("jump"):
                self.assertEqual(world.st["pos"], [0.5, 64.0, 1.5])
                world.st.update(pos=[0.5, 69.0, 1.5], submerged=False)

        world.on_control = swim
        world.on_move = _unreachable_shore
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        drive(skill, ex, state)

        self.assertEqual(skill.verify_done(state), "")
        self.assertTrue(world.control_requests[0].get("forward"))
        self.assertTrue(world.control_requests[1].get("jump"))

    def test_deep_surface_bypasses_floating_platform_and_reaches_real_bank(self) -> None:
        blocks = _floating_ocean_blocks()
        for z in (-12, -11, -10):
            blocks[(5, 62, z)] = blocks[(6, 62, z)] = "stone"
        world = EscapeWorld(pos=(3.5, 59.7, 0.5), blocks=blocks, in_water=True, submerged=True)
        world.st["on_ground"] = False
        ex, state = world.session()
        state.terrain_view = SimpleNamespace(prefetch_names=lambda cells: {
            cell: blocks.get(cell, "air") for cell in cells
        })

        def control(req):
            if not req.get("forward"):
                # The surfacing receipt has clear fluid flags but feet are still airborne.
                world.st.update(pos=[3.5, 62.8, 0.5], in_water=False, submerged=False)
                return
            self.assertTrue(req.get("jump"))
            self.assertAlmostEqual(req["yaw"], 0.0)  # Verified water tangent, not west into the platform.
            world.st["pos"][2] -= 2.6

        def settle(_):
            if not world.st["on_ground"]:
                world.st["in_water"] = True

        def move(dest):
            self.assertEqual(dest[1], 63)
            self.assertGreaterEqual(dest[0], 5.5)
            world.st.update(in_water=False, submerged=False, on_ground=True)

        world.on_control, world.on_move = control, move
        with patch("mcagent.skills.escape.time.sleep", side_effect=settle):
            self.assertTrue(_drive_result(escape_hazard_step(ex, state, "surface"), ex)[0])

        self.assertFalse(state.st["in_water"])
        self.assertTrue(state.st["on_ground"])
        self.assertLess(state.pos[2], -9)
        self.assertTrue(world.move_requests)

    def test_bypassed_platform_is_not_a_swim_target_on_next_dispatch(self) -> None:
        world = EscapeWorld(pos=(3.5, 62.7, 0.5), blocks=_floating_ocean_blocks(), in_water=True)
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": [{"name": "stone", "pos": [1, 63, 0]}]}
        world.on_move = _unreachable_shore
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])

        def swim(req):
            self.assertTrue(req["forward"] and req["jump"])
            self.assertAlmostEqual(req["yaw"], 0)
            world.st["pos"][2] -= 2.6

        world.on_control = swim
        self.assertFalse(_drive_result(escape_water_to_shore(ex, state, max_steps=4), ex)[0])
        self.assertLess(state.pos[2], -9)
        before = state.pos[2]
        self.assertFalse(_drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)[0])
        self.assertLess(state.pos[2], before)
        self.assertEqual(world.move_requests, [])

    def test_stranded_swimmer_returns_to_verified_spawn_after_blind_legs(self) -> None:
        def heading(legs, *, support="stone"):
            world = EscapeWorld(pos=(3.5, 62.7, 0.5), blocks=_floating_ocean_blocks(), in_water=True)
            world.st["on_ground"] = False
            if support is not None:
                world.blocks[(0, 63, 0)] = support
            ex, state = world.session()
            memo_for(state).set_spawn([0, 64, 0])
            search = _open_water_search(state)
            search.bypassed_shore = (1, 64, 0)
            search.shore = (1, 64, 0)
            search.scan_origin = state.pos
            search.rescan_at = time.monotonic() + 60
            search.blind_legs = legs
            yaw, _, mode, _ = _open_water_heading(
                ex, state, voxel_cache_for(state), "overworld", tuple(state.pos), None, set(), submerged=False,
            )
            return yaw, mode, tuple(state.pos)

        yaw, mode, pos = heading(3)
        self.assertEqual(mode, "blind")  # C-566 still keeps the fresh bypass out of the target set.
        # Four blind legs without a shore make the verified respawn column the only lead.
        yaw, mode, pos = heading(4)
        self.assertEqual(mode, "spawn")
        self.assertAlmostEqual(
            math.remainder(yaw, math.tau),
            math.remainder(math.atan2(-(0.5 - pos[0]), -(0.5 - pos[2])), math.tau), places=3,
        )
        # A recorded spawn without solid support under its own feet is not land.
        _, mode, _ = heading(8, support="water")
        self.assertEqual(mode, "blind")

    def test_low_spawn_platform_is_a_landing(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-12, 13) for z in range(-12, 13) for y in range(55, 63)}
        blocks.update({(x, 62, z): "stone" for x in (-1, 0, 1) for z in (-1, 0, 1)})
        world = EscapeWorld(pos=(0.5, 62.3, 3.5), blocks=blocks, in_water=True)
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        ex, state = world.session()
        memo_for(state).set_spawn([0, 63, 0])
        search = _open_water_search(state)
        search.bypassed_shore = (1, 63, 1)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60
        search.blind_legs = 4
        search.spawn_last_resort = True

        def path(dest):
            if dest[1] >= 64.0:
                raise ApiError("path_not_found", "a Y=63 platform has no Y=64 top")
            world.st.update(pos=list(dest), in_water=False, on_ground=True, submerged=False)

        world.on_move = path
        self.assertTrue(_drive_result(escape_water_to_shore(ex, state, max_steps=4), ex)[0])
        self.assertEqual([call for call in world.calls if call[0] == "place"], [])
        self.assertFalse(world.st["in_water"])
        self.assertTrue(world.st["on_ground"])

    def test_failed_direct_spawn_approach_cools_down(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-12, 13) for z in range(-12, 13) for y in range(55, 63)}
        blocks.update({(x, 62, z): "stone" for x in (-1, 0, 1) for z in (-1, 0, 1)})
        world = EscapeWorld(pos=(0.5, 62.3, 3.5), blocks=blocks, in_water=True)
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        ex, state = world.session()
        memo_for(state).set_spawn([0, 63, 0])
        search = _open_water_search(state)
        search.bypassed_shore = (1, 63, 1)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60
        search.blind_legs = 4
        search.spawn_last_resort = True

        def path(dest):
            raise ApiError("path_not_found", "the direct climb failed")

        world.on_move = path
        self.assertFalse(_drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)[0])
        self.assertFalse(search.spawn_last_resort)
        self.assertGreater(search.spawn_failed_until, time.monotonic())
        self.assertEqual(search.blind_legs, 0)

    def test_floating_spawn_platform_places_two_step_ladder_then_climbs(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-10, 11) for z in range(-10, 11) for y in range(55, 63)}
        blocks.update({(x, 63, z): "stone" for x in (-1, 0, 1) for z in (-1, 0, 1)})
        world = EscapeWorld(pos=(2.5, 62.3, 2.5), blocks=blocks, in_water=True, items={"cobblestone": 4})
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])
        search = _open_water_search(state)
        search.bypassed_shore = (1, 64, 1)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60
        search.blind_legs = 4
        search.spawn_last_resort = True
        wet_moves: list[list[float]] = []
        dry_moves: list[list[float]] = []

        def path(dest):
            # Real pathfinding cannot climb the +1.7 block water-to-Y64 step.
            if world.st["in_water"] and dest[1] >= 64.0:
                raise ApiError("path_not_found", "cannot climb a floating platform from water")
            (wet_moves if world.st["in_water"] else dry_moves).append(list(dest))
            world.st.update(pos=list(dest), in_water=False, on_ground=True, submerged=False)

        world.on_move = path
        self.assertTrue(_drive_result(
            escape_water_to_shore(ex, state, max_steps=8, stop_at_open_water=True), ex,
        )[0])
        places = [call for call in world.calls if call[0] == "place"]
        self.assertEqual([call[1]["pos"] for call in places], [[1, 62, 1], [2, 62, 1]])
        self.assertEqual(wet_moves, [[2.5, 63.0, 1.5]])
        self.assertEqual([dest[1] for dest in dry_moves], [64.0])
        self.assertFalse(world.st["in_water"])
        self.assertEqual(world.st["pos"][1], 64.0)

    def test_floating_spawn_ladder_closes_the_water_gap_before_placing(self) -> None:
        # ep-001017 geometry: platform [7687..7689,63,28167..28169] over water, spawn Y=64.
        blocks = {(x, y, z): "water" for x in range(7680, 7700) for z in range(28155, 28180) for y in range(55, 63)}
        blocks.update({(x, 63, z): "stone" for x in range(7687, 7690) for z in range(28167, 28170)})
        world = EscapeWorld(pos=(7685.7, 62.8, 28163.7), blocks=blocks, in_water=True,
                            items={"cobblestone": 8})
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        ex, state = world.session()
        memo_for(state).set_spawn([7688, 64, 28168])
        search = _open_water_search(state)
        search.bypassed_shore = (7688, 64, 28168)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60
        search.blind_legs = 4
        search.spawn_last_resort = True

        def swim(req):
            x, y, z = world.st["pos"]
            step = 1.3 if req.get("forward") else 0.0
            yaw = req.get("yaw", 0.0)
            world.st.update(pos=[x - math.sin(yaw) * step, 62.5, z - math.cos(yaw) * step],
                            in_water=True, on_ground=False, submerged=False)

        def path(dest):
            if world.st["in_water"] and dest[1] >= 64.0:
                raise ApiError("path_not_found", "cannot climb a floating platform from water")
            world.st.update(pos=list(dest), in_water=False, on_ground=True, submerged=False)

        world.on_control = swim
        world.on_move = path
        self.assertTrue(_drive_result(
            escape_water_to_shore(ex, state, max_steps=10, stop_at_open_water=True), ex,
        )[0])
        self.assertTrue(world.control_requests)  # The anchor was 4.6 blocks away; swim one lane first.
        places = [call for call in world.calls if call[0] == "place"]
        self.assertEqual([call[1]["pos"] for call in places],
                         [[7687, 62, 28167], [7687, 62, 28166]])
        self.assertEqual([request["pos"] for request in world.move_requests],
                         [[7687.5, 63.0, 28166.5], [7687.5, 64.0, 28167.5]])
        self.assertFalse(world.st["in_water"])
        self.assertEqual(world.st["pos"], [7687.5, 64.0, 28167.5])

    def test_failed_floating_spawn_ladder_cools_down_and_swims_away(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-10, 11) for z in range(-10, 11) for y in range(55, 63)}
        blocks.update({(x, 63, z): "stone" for x in (-1, 0, 1) for z in (-1, 0, 1)})
        world = EscapeWorld(pos=(2.5, 62.3, 2.5), blocks=blocks, in_water=True)  # no placeables
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])
        search = _open_water_search(state)
        search.bypassed_shore = (1, 64, 1)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60
        search.blind_legs = 4
        search.spawn_last_resort = True

        self.assertFalse(_drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)[0])
        self.assertEqual(world.move_requests, [])
        self.assertFalse(search.spawn_last_resort)
        self.assertGreater(search.spawn_failed_until, time.monotonic())
        self.assertEqual(search.blind_legs, 0)

        def heading(*, failed_until):
            search.spawn_failed_until = failed_until
            search.shore = None
            search.recent_shore = None
            search.bypassed_shore = (1, 64, 1)
            search.scan_origin = state.pos
            search.rescan_at = time.monotonic() + 60
            search.blind_legs = 4
            search.spawn_last_resort = False
            _, _, mode, _ = _open_water_heading(
                ex, state, voxel_cache_for(state), "overworld", tuple(state.pos), None, set(), submerged=False,
            )
            return mode

        self.assertEqual(heading(failed_until=time.monotonic() + 60), "blind")
        self.assertEqual(heading(failed_until=0.0), "spawn")

    def test_last_resort_spawn_swim_is_not_aborted_over_deep_water(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-16, 17) for z in range(-16, 17) for y in range(55, 63)}
        blocks.update({(x, 63, z): "stone" for x in (-1, 0, 1) for z in (-1, 0, 1)})
        world = EscapeWorld(pos=(12.5, 62.3, 0.5), blocks=blocks, in_water=True)
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])
        search = _open_water_search(state)
        search.bypassed_shore = (1, 64, 0)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60
        search.blind_legs = 4
        world.on_control = lambda req: self.assertTrue(req.get("forward") and req.get("jump"))

        self.assertFalse(_drive_result(
            escape_water_to_shore(ex, state, max_steps=2, stop_at_open_water=True), ex,
        )[0])
        self.assertTrue(world.control_requests)  # C-730's no-shore budget guard does not veto the verified target.
        dx, dz = 0.5 - state.pos[0], 0.5 - state.pos[2]
        self.assertAlmostEqual(
            math.remainder(world.control_requests[0]["yaw"], math.tau),
            math.remainder(math.atan2(-dx, -dz), math.tau), places=3,
        )

    def test_deep_water_route_rejects_unknown_or_unsafe_water_support(self) -> None:
        # The third cell below the start or every adjacent lane is not water.
        for columns in (((0, 0),), ((1, 0), (-1, 0), (0, 1), (0, -1))):
            for block in (None, "void_air", "lava"):
                with self.subTest(columns=columns, block=block):
                    blocks = _deep_covered_basin()
                    blocks.update({(x, 58, z): block for x, z in columns})
                    world = EscapeWorld(pos=(0.5, 61.1, 0.5), blocks=blocks, in_water=True, submerged=True)
                    ex, state = world.session()
                    with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                        _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)
                    self.assertEqual(ex.acts, [])

    def test_surface_bobbing_does_not_extend_an_isolated_roof_over_deep_water(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-8, 9) for z in range(-8, 9) for y in range(55, 63)}
        blocks[(0, 63, 0)] = "stone"
        world = EscapeWorld(pos=(1.5, 61.8, 0.5), blocks=blocks, items={"cobblestone": 3},
                            in_water=True, submerged=False)

        world.on_move = _unreachable_shore
        ex, state = world.session()
        _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)
        # Bob one cell higher and drift beside the lone block's open face.
        world.st["pos"] = [2.5, 62.1, 0.5]
        _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)
        self.assertEqual(world.items["cobblestone"], 3)
        self.assertNotIn("place", ex.acts)

    def test_covered_replan_backs_off_nearby_water_treads_across_dispatches(self) -> None:
        tread, neighbor = (1, 64, 0), (0, 64, 1)
        world = EscapeWorld(blocks={
            (0, 64, 0): "water",
            tread: "water",
            (1, 63, 0): "stone",
        }, items={"cobblestone": 3}, in_water=True)
        ex, state = world.session()

        def slip_under_tread(dest):
            self.assertEqual(dest, [1.5, 65.0, 0.5])
            world.st.update(pos=[1.5, 62.0, 0.5], submerged=True, on_ground=False)
            world.blocks[(1, 62, 0)] = world.blocks[(1, 63, 0)] = "water"
            world.invalidate_block_cache()
            raise ApiError("path_not_found", "slipped under tread")

        world.on_move = slip_under_tread
        with patch("mcagent.skills.escape.time") as clock:
            clock.monotonic.return_value = 100.0
            with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                drive(EmergencyEscape(intent="surface"), ex, state)
            self.assertEqual(world.blocks[tread], "cobblestone")

            # Surface again, but the original tread has no clearance. A new
            # dispatch must not extend it by placing another block next to it.
            world.st.update(pos=[0.5, 64.0, 0.5], submerged=False)
            state.set_status(world.status())
            world.blocks.update({(1, 65, 0): "stone", neighbor: "water", (0, 63, 1): "stone"})
            world.invalidate_block_cache()
            world.on_move = _unreachable_shore
            with self.assertRaisesRegex(Replan, "^登岸未完成：仍处于水中$"):
                drive(EmergencyEscape(intent="surface"), ex, state)
            self.assertEqual(world.blocks[neighbor], "water")

            clock.monotonic.return_value += 60.0
            _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)
            self.assertEqual(world.blocks[neighbor], "cobblestone")

    def test_submerged_step_needs_dry_feet_and_head_and_cannot_be_placed_at_head_height(self) -> None:
        for feet, head, places in (
            ("water", "air", False),  # A head-height tread would have dry clearance.
            ("air", "stone", False),
            ("air", None, False),
            ("air", {"name": "air", "properties": {"waterlogged": "true"}}, False),
            ("air", "air", True),
        ):
            with self.subTest(feet=feet, head=head):
                blocks = _basin_blocks(0, 61, 0, depth=2, radius=0)
                blocks.update({(1, 61, 0): "water", (1, 62, 0): feet, (1, 63, 0): head, (1, 64, 0): "air"})
                world = EscapeWorld(pos=(0.5, 61.0, 0.5), blocks=blocks, items={"dirt": 2},
                                    in_water=True, submerged=True)
                ex, state = world.session()
                _, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)

                placed = [step["pos"] for step in steps if step and step["op"] == "place"]
                self.assertEqual(placed, [[1, 61, 0]] if places else [])

    def test_rejects_unknown_waterlogged_lava_blocked_and_unsupported_corridors(self) -> None:
        cases = [
            ((1, 65, 0), None),
            ((1, 65, 0), {}),
            ((1, 65, 0), {"name": "oak_slab", "properties": {"waterlogged": "true"}}),
            ((1, 65, 0), "lava"),
            ((1, 65, 0), "stone"),
            ((1, 62, 0), "air"),
            ((3, 62, 0), "air"),  # the dry ledge has no safe forward runout
        ]
        for cell, block in cases:
            with self.subTest(cell=cell, block=block):
                blocks = _covered_basin()
                _low_east_shore(blocks)
                blocks[cell] = block
                world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                    _drive_result(escape_water_to_shore(ex, state), ex)
                self.assertEqual(ex.acts, [])

    def test_solid_roof_rejects_artificial_wet_undiggable_and_unverified_targets(self) -> None:
        for roof, upper, items in (
            ("stone", "air", {}),
            ({"name": "stone", "diggable": False}, "air", {"stone_pickaxe": 1}),
            ("stone", None, {"stone_pickaxe": 1}),
            ("stone", {"name": "air", "properties": {"waterlogged": True}}, {"stone_pickaxe": 1}),
            ("stone", {"name": "stone", "diggable": False}, {"stone_pickaxe": 1}),
            ("stone", "lava", {"stone_pickaxe": 1}),
            ("stone", "gravel", {"stone_pickaxe": 1}),
            ("stone", "short_grass", {"stone_pickaxe": 1}),
            ("stone_bricks", "air", {"stone_pickaxe": 1}),
            ({"name": "andesite", "properties": {"waterlogged": True}}, "air", {"stone_pickaxe": 1}),
        ):
            with self.subTest(roof=roof, upper=upper, items=items):
                blocks = _covered_basin(roof, open_above=True)
                blocks[(0, 68, 0)] = upper
                world = EscapeWorld(blocks=blocks, items=items, in_water=True, submerged=True)
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                    _drive_result(escape_water_to_shore(ex, state), ex)
                self.assertEqual(ex.acts, [])

    def test_single_stone_equips_digs_and_pulses_vertically_before_normal_shore(self) -> None:
        blocks = _covered_basin(open_above=True)
        blocks[(0, 66, 2)] = "stone"  # only enters ordinary scan after the ascent
        world = EscapeWorld(blocks=blocks, items={"stone_pickaxe": 1}, in_water=True, submerged=True)

        def observe_pulse(req):
            self.assertTrue(req["jump"])
            self.assertFalse(req.get("forward", False))
            self.assertFalse(req.get("back", False))
            self.assertLessEqual(req["ms"], 600)
            world.st.update(pos=[0.5, 65.0, 0.5], submerged=False)

        world.on_control = observe_pulse
        world.on_move = lambda _: world.st.update(in_water=False)
        ex, state = world.session()
        ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=4), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["equip", "dig", "control", "move_to"])
        self.assertEqual(steps[1]["pos"], [0, 66, 0])
        self.assertNotIn("stone", world.items)
        self.assertTrue({(0, 66, 0), (0, 67, 0), (0, 68, 0)} <= set(world.uncached_blocks))

    def test_surface_breaks_natural_roof_with_available_tools(self) -> None:
        for roof, items in (
            ("andesite", {"stone_pickaxe": 1, "iron_pickaxe": 1}),
            ("deepslate", {"iron_pickaxe": 1}),
            ("grass_block", {"iron_shovel": 1}),
            ("podzol", {}),
            ("dirt", {}),
        ):
            with self.subTest(roof=roof):
                world = EscapeWorld(blocks=_covered_basin(roof, open_above=True), items=items,
                                    in_water=True, submerged=True)

                def lift(req):
                    if req.get("wait") is False:  # Release after the standard surface jump.
                        return
                    self.assertTrue(req.get("jump"))
                    self.assertNotIn((0, 66, 0), world.blocks)
                    world.st.update(pos=[0.5, 65.0, 0.5], submerged=False)

                world.on_control = lift
                world.on_move = _unreachable_shore
                ex, state = world.session()
                skill = EmergencyEscape(intent="surface")

                steps = drive(skill, ex, state)

                self.assertEqual(skill.verify_done(state), "")
                self.assertEqual([s["pos"] for s in steps if s and s["op"] == "dig"], [[0, 66, 0]])
                if "iron_pickaxe" in items:
                    self.assertEqual(world.st["held"]["name"], "iron_pickaxe")

    def test_surface_cuts_a_frozen_roof_without_a_solid_floor(self) -> None:
        for roof, items, held, expected_actions in (
            (("ice",), {}, None, ["dig", "control"]),
            (("ice", "snow"), {}, None, ["dig", "dig", "control"]),
            (("packed_ice",), {"iron_pickaxe": 1}, None, ["equip", "dig", "control"]),
            (("blue_ice", "packed_ice", "snow_block"), {"iron_pickaxe": 1}, {"name": "iron_pickaxe"},
             ["dig", "dig", "dig", "control"]),
        ):
            with self.subTest(roof=roof):
                blocks = _basin_blocks(fy=60, depth=6, radius=0)
                cells = [(0, y, 0) for y in range(66, 66 + len(roof))]
                blocks.update(zip(cells, roof))
                world = EscapeWorld(pos=(0.5, 64.7, 0.5), blocks=blocks, items=items,
                                    in_water=True, submerged=True, held=held)
                world.st.update(on_ground=False, oxygen=12)

                def after_dig(pos):
                    cell = tuple(pos)
                    if blocks[cell] == "ice":
                        world.blocks[cell] = "water"  # The broken ice can leave water behind.

                def surface(req):
                    self.assertTrue(req.get("jump"))
                    self.assertTrue(all(world.blocks.get(cell) in (None, "water") for cell in cells))
                    y = 66 if roof[0] == "ice" else 65
                    world.st.update(pos=[0.5, y + 0.5, 0.5], submerged=False)

                world.on_dig, world.on_control = after_dig, surface
                world.on_move = _unreachable_shore
                ex, state = world.session()
                skill = EmergencyEscape(intent="surface")

                with patch.object(world, "dig", wraps=world.dig) as dig:
                    drive(skill, ex, state)

                self.assertEqual(skill.verify_done(state), "")
                self.assertFalse(state.st["submerged"])
                self.assertEqual(ex.acts, expected_actions)
                self.assertEqual([tuple(call.args[0]) for call in dig.call_args_list], cells)
                for material, call in zip(roof, dig.call_args_list):
                    if material in ("packed_ice", "blue_ice"):
                        self.assertEqual(call.kwargs["tool"], "hand")  # Keep the equipped pick.

    def test_surface_breaks_ice_overlapping_only_the_edge_of_the_player(self) -> None:
        feet = (10, 60, 10)
        roof = (9, 62, 10)
        pos = (10.22, 60.5, 10.5)
        blocks = {(x, y, 10): "water" for x in (9, 10) for y in range(57, 63)}
        blocks[roof] = "ice"
        world = EscapeWorld(pos=pos, blocks=blocks, in_water=True, submerged=True)
        world.st.update(on_ground=False, oxygen=8)

        def surface(req):
            self.assertTrue(req.get("jump"))
            self.assertEqual(world.blocks.get(roof), "water")
            world.st.update(pos=[pos[0], 62.0, pos[2]], submerged=False)

        world.on_dig = lambda cell: world.blocks.update({tuple(cell): "water"})
        world.on_control = surface
        ex, state = world.session()
        self.assertEqual(_observed_roof(ex.client, voxel_cache_for(state), "overworld", feet, pos), roof)
        skill = EmergencyEscape(intent="surface")

        steps = drive(skill, ex, state)

        self.assertEqual([step["pos"] for step in steps if step and step["op"] == "dig"], [list(roof)])
        self.assertEqual(ex.acts, ["dig", "control"])
        self.assertFalse(state.st["submerged"])
        self.assertEqual(skill.verify_done(state), "")

    def test_frozen_roof_last_resort_makes_one_cut_except_protected_cells(self) -> None:
        for roof, upper, held, oxygen, protected in (
            ("packed_ice", (), None, 20, None),
            ("blue_ice", (), {"name": "iron_pickaxe"}, 11, None),
            ("ice", ("packed_ice",), None, 20, None),  # Do not start a shaft that needs a missing pick.
            ("ice", ("gravel",), None, 20, None),
            ("ice", ("snow",), None, 20, (0, 67, 0)),
            ("ice", ("ice", "ice", "snow_block"), None, 20, None),  # Beyond the three-cut budget.
        ):
            with self.subTest(roof=roof, upper=upper, oxygen=oxygen, protected=protected):
                blocks = _covered_basin(roof, open_above=True)
                blocks.update({(0, y, 0): material for y, material in enumerate(upper, 67)})
                world = EscapeWorld(blocks=blocks, in_water=True, submerged=True, held=held)
                world.st["oxygen"] = oxygen
                ex, state = world.session()

                with patch("mcagent.skills.escape.is_protected_cell", side_effect=lambda cell: cell == protected):
                    with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                        drive(EmergencyEscape(intent="surface"), ex, state)

                if protected is not None:
                    self.assertNotIn("dig", ex.acts)
                else:
                    self.assertEqual(ex.acts.count("dig"), 1)

    def test_surface_never_digs_protected_natural_roof(self) -> None:
        for roof in ("andesite", "dirt"):
            with self.subTest(roof=roof):
                world = EscapeWorld(blocks=_covered_basin(roof, open_above=True), items={"iron_pickaxe": 1},
                                    in_water=True, submerged=True)
                ex, state = world.session()

                with patch("mcagent.skills.escape.is_protected_cell", return_value=True):
                    with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                        drive(EmergencyEscape(intent="surface"), ex, state)

                self.assertNotIn("dig", ex.acts)

    def test_rechecks_dig_after_equipping_and_opening_after_dig(self) -> None:
        for change in ("column", "held", "stone", "air", "resealed"):
            with self.subTest(change=change):
                world = EscapeWorld(
                    blocks=_covered_basin(open_above=True),
                    items={"stone_pickaxe": 1}, in_water=True, submerged=True,
                )
                def after_equip():
                    if change == "column":
                        world.st["pos"] = [-0.5, 64.0, 0.5]
                    elif change == "held":
                        world.st["held"] = None
                    elif change == "stone":
                        world.blocks[(0, 66, 0)] = "bedrock"
                    elif change == "air":
                        world.blocks[(0, 67, 0)] = None

                world.on_equip = after_equip
                if change == "resealed":
                    world.on_dig = lambda _: world.blocks.update({(0, 66, 0): "stone"})
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                    _drive_result(escape_water_to_shore(ex, state), ex)
                self.assertEqual(ex.acts, ["equip", "dig"] if change == "resealed" else ["equip"])

    def test_sideways_drift_does_not_retry_failed_edge_and_another_route_can_win(self) -> None:
        blocks = _covered_basin()
        # Equal-length east/west routes with solid runout backstops; east is considered first.
        for x in (-1, 1):
            blocks[(x, 63, 0)] = "stone"
            for y in (64, 65):
                blocks[(x, y, 0)] = "air"
                blocks[(2 * x, y, 0)] = "stone"
        world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)

        def observe_pulse(req):
            if len(world.control_requests) == 1:
                self.assertAlmostEqual(req["yaw"], -math.pi / 2)
                world.st["pos"] = [0.5, 64.0, 0.7]
            else:
                self.assertGreater(req["yaw"], 0)
                self.assertLess(req["yaw"], math.pi / 2)  # West and back toward the original z center.
                world.st.update(pos=[-0.5, 64.0, 0.5], in_water=False, submerged=False)

        world.on_move = _unreachable_shore
        world.on_control = observe_pulse
        ex, state = world.session()
        ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["move_to", "control", "control"])

    def test_covered_budget_counts_failed_shore_equip_and_dig(self) -> None:
        for limit in (1, 2, 3, 4):
            with self.subTest(limit=limit):
                blocks = _covered_basin(open_above=True)
                _normal_shore(blocks)
                world = EscapeWorld(blocks=blocks, items={"stone_pickaxe": 1}, in_water=True, submerged=True)
                world.on_move = _unreachable_shore
                ex, state = world.session()
                with self.assertRaisesRegex(Replan, _NO_COVERED_EXIT):
                    _drive_result(escape_water_to_shore(ex, state, max_steps=limit), ex)
                self.assertEqual(ex.acts, ["move_to", "equip", "dig", "control"][:limit])

    def test_covered_control_preemption_propagates_the_same_exception(self) -> None:
        for err in (Replan("动作被安全层抢占: escape_lava"), ApiError("interrupted", "stop")):
            with self.subTest(err=err):
                blocks = _covered_basin()
                _low_east_shore(blocks)
                world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)
                world.on_control = lambda _: (_ for _ in ()).throw(err)
                ex, state = world.session()
                with self.assertRaises(Replan) as raised:
                    _drive_result(escape_water_to_shore(ex, state), ex)
                if isinstance(err, Replan):
                    self.assertIs(raised.exception, err)
                else:
                    self.assertIs(raised.exception.__cause__, err)
                self.assertEqual(ex.acts, ["control"])

    def test_confirmed_dry_shore_triggers_bounded_move_to_and_returns_true(self) -> None:
        blocks = {
            (0, 63, 0): "stone",
            (0, 64, 0): "water",
            (2, 63, 0): "grass_block",
            (2, 64, 0): "air",
            (2, 65, 0): "air",
        }
        world = EscapeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, in_water=True, submerged=False)
        world.on_move = lambda dest: world.st.update({"in_water": False, "submerged": False})
        ex, state = world.session()

        ok, steps = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(world.move_requests[0]["pos"], [2.5, 64.0, 0.5])
        self.assertEqual(world.move_requests[0]["timeout"], 7.5)
        self.assertLessEqual(world.move_requests[0]["rng"], 0.4)

    def test_aims_one_block_higher_behind_a_three_sided_lip(self) -> None:
        blocks = {(x, 62, z): "water" for x, z in ((0, 0), (1, 0), (2, -1), (2, 1))}
        blocks.update({(2, 62, 0): "grass_block", (3, 63, 0): "grass_block"})
        world = EscapeWorld(pos=(0.5, 62.1, 0.5), blocks=blocks, in_water=True)
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()

        self.assertTrue(_drive_result(escape_water_to_shore(ex, state), ex)[0])
        self.assertEqual(world.move_requests, [{"pos": [3.5, 64.0, 0.5], "rng": 1, "timeout": 7.5}])

    def test_prefers_wider_shore_over_unbacked_tip(self) -> None:
        blocks = {(x, 62, z): "water" for x, z in ((0, 0), (1, 0), (2, -1), (2, 1))}
        blocks.update({(2, 62, 0): "sand", (0, 62, 3): "sand"})
        world = EscapeWorld(pos=(0.5, 62.1, 0.5), blocks=blocks, in_water=True)
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()

        self.assertTrue(_drive_result(escape_water_to_shore(ex, state), ex)[0])
        self.assertEqual([r["pos"] for r in world.move_requests], [[0.5, 63.0, 3.5]])

    def test_only_available_narrow_tip_is_still_climbed(self) -> None:
        blocks = {(x, y, z): "water" for x, z in ((0, 0), (1, -1), (1, 1)) for y in (61, 62)}
        blocks[(1, 62, 0)] = "stone"
        # A wall behind the only low tread stops the pulse without offering another landing.
        blocks.update({(2, y, 0): "stone" for y in (62, 63, 64)})
        world = EscapeWorld(pos=(0.7, 62.1, 0.5), blocks=blocks, in_water=True)

        def control(req):
            if req.get("forward"):
                world.st.update(pos=[1.5, 63, 0.5], in_water=False, on_ground=True)
            elif req.get("jump"):
                world.st["pos"][1] = 62.75

        world.on_control = control
        ex, state = world.session()
        with patch("mcagent.skills.escape.time.sleep"):
            ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)
        self.assertTrue(ok)
        self.assertEqual([s.get("reason") for s in steps], ["shore_float", "shore_climb", None])
        self.assertEqual(world.move_requests, [])

    def test_range_one_landing_on_lip_takes_another_step_inland(self) -> None:
        class LipLanding(EscapeWorld):
            def move_to(self, *args, pos, rng, **kwargs):
                if rng == 1:
                    pos = [2.5, 63.0, 0.5]  # GoalNear can stop short of the inland target.
                return super().move_to(*args, pos=pos, rng=rng, **kwargs)

        blocks = {(1, 62, 0): "water", (2, 62, 0): "grass_block", (3, 62, 0): "grass_block"}
        world = LipLanding(pos=(0.5, 62.1, 0.5), blocks=blocks, in_water=True)
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()
        with patch("mcagent.skills.escape.time.sleep"):
            self.assertTrue(_drive_result(escape_water_to_shore(ex, state), ex)[0])
        self.assertEqual(state.pos, [3.5, 63.0, 0.5])
        self.assertEqual([r["rng"] for r in world.move_requests], [1, 0.4])

    def test_grounded_waterline_rebound_is_not_a_landing(self) -> None:
        blocks = {(x, 62, z): "water" for x, z in ((1, 0), (2, -1), (2, 1))}
        blocks[(2, 62, 0)] = "sand"
        world = EscapeWorld(pos=(0.5, 62.1, 0.5), blocks=blocks, in_water=True)
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()

        def rebound(_):
            world.st.update(pos=[1.5, 62.2, 0.5], in_water=True, on_ground=False)

        with patch("mcagent.skills.escape.time.sleep", side_effect=rebound):
            self.assertFalse(_drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)[0])
        self.assertTrue(state.snapshot()["in_water"])
        self.assertEqual(world.move_requests[0]["timeout"], 7.5)

    def test_failed_shore_move_places_reachable_water_tread_before_swimming(self) -> None:
        blocks = {(x, 62, 0): "water" for x in range(3)}
        blocks.update({(1, 61, 0): "stone", (3, 62, 0): "grass_block"})
        world = EscapeWorld(pos=(0.5, 62.1, 0.5), blocks=blocks, items={"dirt": 1}, in_water=True)

        def move(dest):
            if dest[0] == 3.5:
                raise ApiError("path_not_found", "waterline obstructed")
            world.st.update(in_water=False, on_ground=True)

        world.on_move = move
        ex, state = world.session()
        with patch("mcagent.skills.escape.time.sleep"):
            self.assertTrue(_drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)[0])
        self.assertEqual(world.blocks[(1, 62, 0)], "dirt")
        self.assertEqual(ex.acts, ["move_to", "place", "move_to"])
        self.assertEqual([r["pos"] for r in world.move_requests], [[3.5, 63.0, 0.5], [1.5, 63.0, 0.5]])

    def test_first_failed_shore_move_slides_to_a_new_bank_without_a_tread(self) -> None:
        blocks = {(0, y, z): "water" for y in (61, 62) for z in range(-5, 1)}
        blocks.update({(2, 62, 0): "stone", (2, 62, -4): "stone"})
        world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, in_water=True)

        def move(dest):
            if dest[2] == 0.5:
                raise ApiError("path_not_found", "blocked bank")
            world.st.update(in_water=False, on_ground=True)

        def swim(req):
            self.assertAlmostEqual(req["yaw"], 0.0)
            self.assertEqual(req["ms"], 700)
            world.st["pos"][2] -= 2.4

        world.on_move, world.on_control = move, swim
        ex, state = world.session()
        ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)
        self.assertTrue(ok)
        self.assertEqual([s.get("reason") for s in steps], [None, "shore_slide", None])
        self.assertEqual(state.pos, [2.5, 63.0, -3.5])

    def test_hostile_near_shore_does_not_extend_move_budget(self) -> None:
        world = EscapeWorld(pos=(0.5, 62.1, 0.5), blocks={(0, 62, 0): "water", (3, 62, 0): "grass_block"},
                            in_water=True, nearest_hostile={
                                "id": 1, "name": "zombie", "dist": 15.2, "pos": [-14.7, 62, 0.5],
                            })
        world.on_move = _unreachable_shore
        ex, state = world.session()
        self.assertFalse(_drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)[0])
        self.assertEqual([r["timeout"] for r in world.move_requests], [2.2])

    def test_night_shore_move_keeps_recent_drowning_risk_until_afloat(self) -> None:
        for submerged, expected_timeout in ((True, 2.2), (False, 7.5)):
            with self.subTest(submerged=submerged):
                blocks = {(0, 62, 0): "water", (3, 62, 0): "stone"}
                if submerged:
                    blocks[(0, 63, 0)] = "water"
                world = EscapeWorld(
                    pos=(0.5, 62.1, 0.5), blocks=blocks, in_water=True, submerged=submerged,
                )
                world.st.update(is_day=False, on_ground=False)
                world.on_move = lambda _: world.st.update(in_water=False, submerged=False, on_ground=True)
                ex, state = world.session()
                state.last_hurt_at = time.monotonic()
                state.last_hurt_info = {"source": "drown"}

                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1, night_surface=True), ex)

                self.assertTrue(ok)
                self.assertEqual([r["timeout"] for r in world.move_requests], [expected_timeout])

    def test_shore_move_survives_drowning_ticks_but_still_stops_on_other_hurt(self) -> None:
        class HurtDuringMove(EscapeWorld):
            def move_to(self, *args, stop_on=None, **kwargs):
                for _ in range(2):
                    self.st["health"] -= 2
                    if stop_on is None or "hurt" in stop_on:
                        raise ApiError("interrupted", "受击中断", {"cause": "hurt", "health": self.st["health"]})
                self.st.update(in_water=False, submerged=False, on_ground=True)
                return super().move_to(*args, stop_on=stop_on, **kwargs)

        for submerged, oxygen, reaches_shore in ((True, -1, True), (True, 6, True),
                                                  (True, 20, False), (False, -1, False)):
            with self.subTest(submerged=submerged, oxygen=oxygen):
                blocks = {(0, 64, 0): "water", (0, 65, 0): "water", (2, 63, 0): "stone"}
                world = HurtDuringMove(blocks=blocks, in_water=True, submerged=submerged)
                world.st["oxygen"] = oxygen
                ex, state = world.session()
                flow = escape_water_to_shore(ex, state, max_steps=1)

                if reaches_shore:
                    ok, _ = _drive_result(flow, ex)
                    self.assertTrue(ok)
                    self.assertEqual(state.pos, [2.5, 64.0, 0.5])
                    self.assertEqual(state.hp, 16)
                else:
                    with self.assertRaisesRegex(Replan, "受击中断"):
                        _drive_result(flow, ex)
                    self.assertTrue(world.st["in_water"])

    def test_trapped_basin_places_step_block_with_cobblestone_then_climbs(self) -> None:
        # 1 格深水池：中心 (0, 64, 0) 为水，周围 (1, 64, 0) 为水且下方 (1, 63, 0) 为石头，
        # 外围墙高 1 格到 y=64，需垫高方块才能上墙顶
        blocks = _basin_blocks(0, 64, 0, depth=1, radius=1)
        # 拆掉外围一圈高于 y=64 的石头，只让水盆周围有 1 格高干岸（但先铺满水导致周围 y=64 均是水，无 dy=0 干岸）
        # 使 (1, 64, 0) 垫块后，(1, 65, 0) 成为合法干岸
        for x in range(-2, 3):
            for z in range(-2, 3):
                if abs(x) == 2 or abs(z) == 2:
                    blocks[(x, 64, z)] = "water"
                    blocks.pop((x, 65, z), None)
                    blocks.pop((x, 66, z), None)
        world = EscapeWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"cobblestone": 2},
            in_water=True,
            submerged=False,
        )

        def climb_step(req):
            if req.get("forward") and req.get("jump"):
                x, z = round(-math.sin(req["yaw"])), round(-math.cos(req["yaw"]))
                self.assertEqual(world.blocks[x, 64, z], "cobblestone")
                world.st.update(pos=[x + 0.5, 65.0, z + 0.5], in_water=False, on_ground=True)

        world.on_control = climb_step
        ex, state = world.session()

        ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=4), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["place", "control"])
        self.assertEqual(steps[0]["op"], "place")
        self.assertEqual(steps[0]["item"], "cobblestone")
        x, y, z = steps[0]["pos"]
        self.assertEqual(state.pos, [x + 0.5, y + 1.0, z + 0.5])

    def test_night_water_pillar_continues_after_place_submerges_player(self) -> None:
        for landing in ("pillar", "midair", "other_block"):
            with self.subTest(landing=landing):
                column = [(1, y, 0) for y in range(60, 63)]
                blocks = {(0, y, 0): "water" for y in range(55, 63)}
                blocks.update(dict.fromkeys(column, "water"))
                blocks[1, 59, 0] = "stone"
                world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, items={"cobblestone": 8}, in_water=True)
                world.st.update(is_day=False, on_ground=False, oxygen=20)
                ex, state = world.session()
                placed = []
                floats = []

                def place(item, pos):
                    x, y, z = pos
                    self.assertIn(world.blocks[x, y - 1, z], {"stone", "cobblestone"})
                    placed.append(tuple(pos))
                    world.st.update(pos=[0.5, 60.8, 0.5], submerged=True, oxygen=20)

                def control(keys):
                    if not keys.get("jump") or placed != column:
                        return
                    if not keys.get("forward"):
                        floats.append(keys["ms"])
                        surfaced = len(floats) >= 2
                        world.st.update(pos=[0.5, 62.85 if surfaced else 61.85, 0.5], submerged=not surfaced)
                    elif len(floats) >= 2:
                        if landing == "other_block":
                            world.blocks[2, 62, 0] = "stone"
                        world.st.update(
                            pos=[2.5 if landing == "other_block" else 1.5, 63.0, 0.5],
                            in_water=False, submerged=False, on_ground=landing != "midair",
                        )

                world.on_place = place
                world.on_control = control
                ok, _ = _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

                self.assertEqual(placed, column)
                self.assertEqual(floats, [500, 500])
                self.assertEqual(ok, landing == "pillar")
                self.assertEqual(world.items["cobblestone"], 5)
                if ok:
                    self.assertEqual(state.pos, [1.5, 63.0, 0.5])

    def test_water_pillar_surfaces_before_continuing_with_low_oxygen(self) -> None:
        for recovers in (True, False):
            with self.subTest(recovers=recovers):
                blocks = {(x, y, 0): "water" for x in (0, 1) for y in range(56, 63)}
                blocks[1, 59, 0] = "stone"
                world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, items={"cobblestone": 8}, in_water=True)
                world.st.update(is_day=False, on_ground=False, oxygen=20)
                ex, state = world.session()
                placed = []
                floats = []

                def place(item, pos):
                    placed.append(pos[1])
                    if len(placed) == 1:
                        world.st.update(pos=[0.5, 60.8, 0.5], submerged=True, oxygen=8)

                def control(keys):
                    if not keys.get("jump"):
                        return
                    if not keys.get("forward"):
                        floats.append(keys["ms"])
                        if recovers and len(floats) == 2:
                            world.st.update(pos=[0.5, 62.85, 0.5], submerged=False, oxygen=20)
                    elif placed == [60, 61, 62]:
                        world.st.update(pos=[1.5, 63, 0.5], in_water=False, on_ground=True)

                world.on_place = place
                world.on_control = control
                ok, _ = _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

                self.assertEqual(floats, [500, 500])
                self.assertEqual(placed, [60, 61, 62] if recovers else [60])
                self.assertEqual(ok, recovers)

    def test_water_pillar_requires_night_or_threat_material_and_observed_safe_geometry(self) -> None:
        for is_day, hostile, count, floor, roof, should_build in (
            (True, None, 8, "stone", "air", False),
            (True, {"name": "skeleton", "dist": 15}, 8, "stone", "air", True),
            (False, None, 3, "stone", "air", False),
            (False, None, 8, None, "air", False),
            (False, None, 8, "stone", "stone", False),
        ):
            with self.subTest(day=is_day, hostile=hostile, count=count, floor=floor, roof=roof):
                blocks = {(x, y, 0): "water" for x in (0, 1) for y in range(56, 63)}
                blocks[1, 59, 0] = floor
                blocks[1, 64, 0] = roof
                world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, items={"dirt": count},
                                    in_water=True, nearest_hostile=hostile)
                world.st.update(is_day=is_day, on_ground=False)
                ex, state = world.session()

                _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

                self.assertEqual(world.items["dirt"], count - 3 if should_build else count)
                if should_build:
                    self.assertEqual(world.blocks[1, 62, 0], "dirt")

    def test_night_water_pillar_uses_the_cliff_side_without_a_reachable_bottom(self) -> None:
        blocks = {(x, y, 0): "water" for x in (0, 1) for y in range(55, 63)}
        blocks.update({(2, y, 0): "stone" for y in range(61, 66)})
        world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, items={"cobblestone": 4}, in_water=True)
        world.st.update(is_day=False, on_ground=False)
        ex, state = world.session()

        def control(keys):
            if world.blocks[1, 62, 0] != "cobblestone":
                return  # Can't approach or slide along the high bank.
            if keys.get("forward") and keys.get("jump"):
                world.st.update(pos=[1.5, 63, 0.5], in_water=False, on_ground=True)
            elif keys.get("jump"):
                world.st["pos"][1] = 62.85

        world.on_control = control
        ok, _ = _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

        self.assertTrue(ok)
        self.assertEqual([call["pos"] for op, call in world.calls if op == "place"], [[1, 61, 0], [1, 62, 0]])
        self.assertEqual(world.move_requests, [])

    def test_water_pillar_approaches_a_column_two_blocks_away_with_jump(self) -> None:
        blocks = {(x, y, 0): "water" for x in range(3) for y in range(56, 63)}
        blocks[2, 59, 0] = "stone"
        blocks[1, 59, 0] = "kelp_plant"  # Exclude a second column anchored to the side of the exposed stone.
        world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, items={"cobblestone": 8}, in_water=True)
        world.st.update(is_day=False, on_ground=False, oxygen=20)
        ex, state = world.session()

        def control(keys):
            if keys.get("forward") and keys.get("jump"):
                if world.blocks[2, 62, 0] == "cobblestone":
                    world.st.update(pos=[2.5, 63, 0.5], in_water=False, on_ground=True)
                else:
                    world.st["pos"] = [1.5, 62.85, 0.5]
            elif keys.get("forward"):
                world.st.update(pos=[1.5, 60.8, 0.5], submerged=True, oxygen=8)

        world.on_control = control
        ok, _ = _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

        self.assertTrue(ok)
        self.assertEqual(state.pos, [2.5, 63, 0.5])
        self.assertEqual([call["pos"] for op, call in world.calls if op == "place"], [[2, y, 0] for y in range(60, 63)])

    def test_five_block_pillar_reaches_bottom_with_one_checked_dip(self) -> None:
        blocks = {(x, y, 0): "water" for x in (0, 1) for y in range(56, 63)}
        blocks[1, 57, 0] = "stone"
        world = EscapeWorld(pos=(0.5, 62.4, 0.5), blocks=blocks, items={"cobblestone": 5}, in_water=True)
        world.st.update(is_day=False, on_ground=False, oxygen=20)
        ex, state = world.session()

        def control(keys):
            if keys.get("sneak"):
                world.st.update(pos=[0.5, 60.9, 0.5], submerged=True, oxygen=18)
            elif keys.get("forward") and keys.get("jump"):
                world.st.update(pos=[1.5, 63, 0.5], in_water=False, on_ground=True)
            elif keys.get("jump"):
                world.st.update(pos=[0.5, 62.85, 0.5], submerged=False)

        world.on_control = control
        ok, _ = _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

        self.assertTrue(ok)
        self.assertEqual([call["pos"] for op, call in world.calls if op == "place"], [[1, y, 0] for y in range(58, 63)])
        self.assertEqual(sum(req.get("sneak") is True for req in world.control_requests), 1)

    def test_placed_dirt_is_climbed_first_and_never_dug_as_bank_or_roof(self) -> None:
        for under_step in (False, True):
            with self.subTest(under_step=under_step):
                tread = (1, 64, 0)
                blocks = {(0, 64, 0): "water", tread: "water", (1, 63, 0): "stone"}
                world = EscapeWorld(blocks=blocks, items={"dirt": 1}, in_water=True)
                other_floor = (-1, 63, 0)
                world.on_place = lambda *_: world.blocks.update({other_floor: "stone"})

                def miss_first_climb(dest):
                    if len(world.move_requests) == 1:
                        self.assertEqual(dest, [1.5, 65.0, 0.5])
                        world.blocks.pop(other_floor)
                        if under_step:
                            world.st.update(pos=[1.5, 63.2, 0.5], on_ground=False)
                            world.blocks[(1, 63, 0)] = "water"
                        else:
                            world.blocks[(1, 66, 0)] = "stone"  # No longer a dry stand, but still a soft bank.
                        world.invalidate_block_cache()
                    raise ApiError("path_not_found", "cannot mount tread")

                world.on_move = miss_first_climb
                ex, state = world.session()
                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

                self.assertFalse(ok)
                self.assertEqual(ex.acts[:2], ["place", "move_to"])
                self.assertNotIn(("dig", {"pos": list(tread)}), world.calls)
                self.assertEqual(world.blocks[tread], "dirt")

    def test_shore_forward_jump_needs_ground_contact_not_just_dry_flags(self) -> None:
        for landed in (False, True):
            with self.subTest(landed=landed):
                blocks = {(0, 62, 0): "water", (0, 61, 0): "stone"}
                blocks.update({(x, 62, 0): "sand" for x in range(1, 6)})
                world = EscapeWorld(pos=(0.7, 62.1, 0.5), blocks=blocks, in_water=True)
                world.st["on_ground"] = False

                def control(req):
                    if req.get("forward"):
                        self.assertGreater(req["ms"], 500)
                        world.st.update(pos=[1.5, 63.35, 0.5], in_water=False, on_ground=False)
                    elif req.get("jump"):
                        world.st["pos"][1] = 62.75
                    elif landed:
                        world.st.update(pos=[1.5, 63, 0.5], on_ground=True)

                world.on_control = control
                ex, state = world.session()
                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

                self.assertEqual(ok, landed)
                self.assertEqual(world.control_requests[0]["ms"], 450)
                self.assertEqual(world.control_requests[1]["ms"], 850)
                self.assertTrue(world.control_requests[0]["jump"])
                self.assertFalse(world.control_requests[0].get("forward", False))
                self.assertTrue(world.control_requests[1]["forward"] and world.control_requests[1]["jump"])
                self.assertEqual(world.move_requests, [])

    def test_shore_move_uses_precise_range_and_checks_water_at_feet(self) -> None:
        class NearGoalWorld(EscapeWorld):
            def move_to(self, *args, pos, rng, **kwargs):
                if math.dist(self.st["pos"], pos) <= rng:
                    return {"pos": self.st["pos"]}  # GoalNear accepts without moving.
                return super().move_to(*args, pos=pos, rng=rng, **kwargs)

        for flooded in (False, True):
            with self.subTest(flooded=flooded):
                blocks = {(0, 64, 0): "water", (1, 63, 0): "stone"}
                world = NearGoalWorld(pos=(0.56, 64, 0.5), blocks=blocks, in_water=True)

                def on_move(_):
                    world.st.update(in_water=False, on_ground=True)
                    if flooded:
                        world.blocks[(1, 64, 0)] = "water"

                world.on_move = on_move
                ex, state = world.session()
                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

                self.assertEqual(ok, not flooded)
                self.assertEqual(world.st["pos"], [1.5, 64.0, 0.5])

    def test_high_bank_guides_step_placement_toward_the_cliff(self) -> None:
        blocks = {(0, y, 0): "water" for y in range(59, 63)}
        for x in (-1, 1):
            blocks[(x, 61, 0)] = "stone"
            blocks[(x, 62, 0)] = "water"
        blocks.update({(-2, y, 0): "stone" for y in range(61, 65)})
        world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, items={"cobblestone": 2}, in_water=True)
        world.st["on_ground"] = False
        ex, state = world.session()

        _, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=1, stop_at_open_water=True), ex)

        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(steps[0]["pos"], [-1, 62, 0])

    def test_high_bank_slides_to_a_lower_exit_without_pathfinding_up_the_wall(self) -> None:
        blocks = {(0, y, z): "water" for y in range(59, 63) for z in range(8)}
        blocks.update({(1, y, 0): "stone" for y in range(59, 66)})
        # Beyond the point-read shore search until the bot first moves one cell along the bank.
        blocks[(1, 61, 5)] = "stone"
        world = EscapeWorld(pos=(0.5, 62.2, 0.5), blocks=blocks, in_water=True)
        world.st["on_ground"] = False
        world.on_control = lambda req: _swim_one_block(world, req) if req.get("forward") else None
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 68, -24])

        ok, steps = _drive_result(escape_water_to_shore(ex, state, stop_at_open_water=True), ex)

        self.assertTrue(ok)
        self.assertEqual(steps[0]["reason"], "shore_slide")
        self.assertEqual([req["pos"] for req in world.move_requests], [[1.5, 62.0, 5.5]])

    def test_high_radar_and_recent_footing_guide_swim_instead_of_open_water_backoff(self) -> None:
        for source, bank_x in (("radar", 8), ("history", 2)):
            with self.subTest(source=source):
                blocks = {(x, y, 0): "water" for x in range(3) for y in range(58, 63)}
                blocks[(bank_x, 65, 0)] = "stone"
                start = (0.5, 62.2, 0.5) if source == "radar" else (bank_x + 0.5, 66, 0.5)
                world = EscapeWorld(pos=start, blocks=blocks, in_water=source == "radar")
                ex, state = world.session()
                if source == "radar":
                    world.find_blocks_reply = {"blocks": [{"name": "stone", "pos": [bank_x, 65, 0]}]}
                else:
                    # Recently observed dry ground can still guide us when the voxel is no longer visible.
                    world.blocks[(bank_x, 65, 0)] = None
                world.st.update(pos=[0.5, 62.2 if source == "radar" else 61.8, 0.5],
                                in_water=True, on_ground=False)
                state.set_status(world.status())
                memo_for(state).set_spawn([0, 68, -24])
                world.on_control = lambda req: _swim_one_block(world, req) if req.get("forward") else None

                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1, stop_at_open_water=True), ex)

                self.assertFalse(ok)
                self.assertGreater(state.pos[0], 1.4)
                self.assertAlmostEqual(state.pos[2], 0.5)
                self.assertEqual(world.move_requests, [])

    def test_two_failed_climbs_swim_tangent_and_rescan_for_a_lower_shore(self) -> None:
        blocks = {(0, y, z): "water" for y in (61, 62) for z in range(-15, 1)}
        blocks.update({(1, y, 0): "sandstone" for y in (62, 63)})
        blocks[(1, 61, -11)] = "stone"
        world = EscapeWorld(pos=(0.5, 62.3, 0.5), blocks=blocks, in_water=True)
        world.st["on_ground"] = False

        def on_move(dest):
            if dest[1] == 64.0:
                raise ApiError("path_not_found", "steep bank")
            world.st.update(in_water=False, on_ground=True)

        def on_control(req):
            self.assertTrue(req["forward"])
            self.assertAlmostEqual(req["yaw"], 0.0)  # -Z is tangent to the east bank.
            self.assertEqual(len(world.move_requests), 2)
            world.st["pos"][2] -= 2.6

        world.on_move = on_move
        world.on_control = on_control
        ex, state = world.session()
        ok, _ = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual([req["pos"] for req in world.move_requests], [
            [1.5, 64.0, 0.5], [1.5, 64.0, 0.5], [1.5, 62.0, -10.5],
        ])
        self.assertEqual(ex.acts, ["move_to", "move_to", *["control"] * 4, "move_to"])

    def test_trapped_basin_without_blocks_swims_via_control(self) -> None:
        blocks = _basin_blocks(0, 64, 0, depth=2, radius=0)
        world = EscapeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={}, in_water=True, submerged=False)
        ex, state = world.session()

        ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertFalse(ok)
        self.assertEqual(ex.acts, ["control", "control", "control"])
        self.assertEqual(len(steps), 3)
        for req in world.control_requests:
            self.assertTrue(req["forward"])
            self.assertTrue(req["jump"])
            self.assertEqual(req["ms"], 600)
            self.assertIn("yaw", req)
        # 验证朝向有轮换
        yaws = [req["yaw"] for req in world.control_requests]
        self.assertEqual(len(set(yaws)), 3)

    def test_open_water_changes_heading_across_escape_dispatches_even_with_progress(self) -> None:
        world = EscapeWorld(in_water=True)
        world.on_control = lambda req: _swim_one_block(world, req)
        ex, state = world.session()
        start = world.st["pos"]

        for _ in range(8):
            ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)
            self.assertFalse(ok)
            self.assertLess(math.dist(start, world.st["pos"]), 5.0)

        self.assertGreater(len({req["yaw"] for req in world.control_requests}), 1)

    def test_open_water_prefers_nearest_recent_dry_footing_over_spawn(self) -> None:
        world = EscapeWorld(pos=(0.5, 63.0, -18.5), blocks={(0, 62, -19): "stone", (24, 62, 0): "stone"})
        world.st.update(is_day=False)
        ex, state = world.session()
        state.set_status({**world.status(), "pos": [24.5, 63.0, 0.5]})
        world.st.update(pos=[0.5, 62.8, 0.5], in_water=True, on_ground=False)
        state.set_status(world.status())
        memo_for(state).set_spawn([0, 63, 28])
        world.on_control = lambda req: _swim_one_block(world, req)

        ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        self.assertFalse(ok)
        self.assertAlmostEqual(state.pos[0], 0.5)
        self.assertAlmostEqual(state.pos[2], -0.5)
        self.assertEqual(world.move_requests, [])

    def test_open_water_swims_south_toward_known_spawn_across_dispatches(self) -> None:
        world = EscapeWorld(in_water=True)
        world.on_control = lambda req: _swim_one_block(world, req)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 70, 32])

        for _ in range(4):
            before = world.st["pos"][2]
            ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)
            self.assertFalse(ok)
            self.assertGreater(world.st["pos"][2], before + 0.9)
        self.assertEqual(world.move_requests, [])

    def test_memo_camp_guides_open_water_swim_before_blind_or_spawn(self) -> None:
        # Both when the spawn platform was just bypassed and when the near spawn
        # cell is otherwise admissible, the recorded camp bearing wins.
        for bypassed in ((1, 64, 0), None):
            with self.subTest(bypassed=bypassed):
                world = EscapeWorld(pos=(3.5, 62.3, 0.5), blocks=_floating_ocean_blocks(), in_water=True)
                world.st["on_ground"] = False
                world.find_blocks_reply = {"blocks": []}
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_spawn([0, 64, 0])
                memo.set_camp([40, 63, 0])
                search = _open_water_search(state)
                search.bypassed_shore = bypassed
                search.scan_origin = state.pos
                search.rescan_at = time.monotonic() + 60

                yaw, search, mode, swim_shore = _open_water_heading(
                    ex, state, voxel_cache_for(state), "overworld", tuple(state.pos), None, set(),
                    submerged=False,
                )

                self.assertEqual(mode, "shore")
                self.assertIsNone(swim_shore)  # A recorded bearing, not a pathfinder destination.
                self.assertEqual(search.memo_guide, (40, 63, 0))
                dx, dz = 40.5 - state.pos[0], 0.5 - state.pos[2]
                self.assertAlmostEqual(
                    math.remainder(yaw, math.tau), math.remainder(math.atan2(-dx, -dz), math.tau), places=3,
                )

    def test_memo_landmark_guides_but_same_platform_or_far_records_do_not(self) -> None:
        def bearing(landmark, *, start=(3.5, 62.3, 0.5), bypassed=(1, 64, 0)):
            world = EscapeWorld(pos=start, blocks=_floating_ocean_blocks(), in_water=True)
            world.st["on_ground"] = False
            ex, state = world.session()
            memo_for(state).record_landmark("savanna", list(landmark))
            search = _open_water_search(state)
            search.bypassed_shore = bypassed
            return _memo_land_bearing(
                state, "overworld", tuple(state.pos), search, set(), bypassed=bypassed,
            )

        # ep-001017: the savanna records were 70-83 m away while the 16 m radar saw only water.
        self.assertEqual(bearing((40, 69, 0)), (40, 69, 0))
        # A record sharing the bypassed floating platform is not mainland; 6 m is its footprint.
        self.assertIsNone(bearing((12, 68, 0), start=(30.5, 62.3, 0.5), bypassed=(6, 64, 0)))
        self.assertEqual(bearing((13, 69, 0), start=(30.5, 62.3, 0.5), bypassed=(6, 64, 0)), (13, 69, 0))
        # A cave record and a 96 m-plus mainland record cannot be swum to from the surface.
        self.assertIsNone(bearing((40, 30, 0)))
        self.assertIsNone(bearing((103, 69, 0)))

    def test_memo_camp_heading_survives_radar_rescans_inside_the_window(self) -> None:
        world = EscapeWorld(pos=(3.5, 62.3, 0.5), in_water=True)
        world.st["on_ground"] = False
        world.find_blocks_reply = {"blocks": []}
        world.on_control = lambda req: _swim_one_block(world, req)
        ex, state = world.session()
        memo_for(state).set_camp([40, 63, 0])
        search = _open_water_search(state)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() - 1  # Rescan the 16 m radar on every dispatch.

        for _ in range(6):
            ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)
            self.assertFalse(ok)

        self.assertGreater(world.st["pos"][0], 8.0)
        self.assertEqual(world.move_requests, [])
        # Every dispatch keeps the memo bearing instead of blind-turning off it.
        self.assertTrue(world.control_requests)
        self.assertTrue(all(req["yaw"] < -1.5 for req in world.control_requests))

    def test_memo_land_guide_swims_to_the_real_island_shore(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-9, 41) for z in range(-9, 10) for y in (61, 62)}
        blocks.update({(x, 60, z): "stone" for x in range(-9, 41) for z in range(-9, 10)})
        blocks.update({(x, y, z): "sand" for x in range(40, 45) for z in range(-9, 10) for y in (62, 63)})
        blocks.update({(x, y, z): "air" for x in range(40, 45) for z in range(-9, 10) for y in (64, 65)})
        world = EscapeWorld(pos=(0.5, 62.0, 0.5), blocks=blocks, in_water=True)
        world.st["on_ground"] = False
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_spawn([0, 64, 0])
        memo.set_camp([40, 63, 0])
        search = _open_water_search(state)
        search.scan_origin = state.pos
        search.rescan_at = time.monotonic() + 60

        def radar(types=None, radius=16, limit=32, properties=None, mature=None):
            x, _, z = world.st["pos"]
            if math.hypot(40.5 - x, 0.5 - z) > 16:
                return {"blocks": []}
            return {"blocks": [{"name": "sand", "pos": [40, 63, 0]}]}

        def move(dest):
            world.st.update(pos=[float(dest[0]), 64.0, float(dest[2])], in_water=False,
                            submerged=False, on_ground=True)

        world.find_blocks = radar
        world.on_control = lambda req: _swim_one_block(world, req)
        world.on_move = move

        ok = False
        for _ in range(6):
            ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=10), ex)
            if ok:
                break

        self.assertTrue(ok)
        self.assertFalse(state.st["in_water"])
        self.assertGreaterEqual(state.pos[0], 39.0)
        self.assertGreaterEqual(len(world.control_requests), 20)
        self.assertTrue(all(req["yaw"] < -1.5 for req in world.control_requests))
        self.assertGreaterEqual(world.move_requests[-1]["pos"][0], 40.0)

    def test_near_spawn_swims_out_from_under_reef_before_trying_to_surface(self) -> None:
        start = (-0.5, 61.2, -0.5)
        world = EscapeWorld(pos=start, blocks={(0, 63, 0): "stone"}, in_water=True, submerged=True)
        world.find_blocks_reply = {"blocks": [{"name": "stone", "pos": [0, 63, 0]}]}
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])

        def swim(req: dict) -> None:
            x, y, z = world.st["pos"]
            distance = math.hypot(x - start[0], z - start[2])
            if req.get("forward"):
                toward_spawn = -math.sin(req["yaw"]) - math.cos(req["yaw"])
                if world.st["submerged"] and distance < 2.5:
                    self.assertLessEqual(toward_spawn, 1e-9)
                    self.assertFalse(req.get("jump"))
                if toward_spawn <= 1e-9:
                    _swim_one_block(world, req)  # The reef blocks progress toward spawn.
            if world.st["submerged"] and req.get("jump") and distance >= 2.5:
                world.st["pos"][1] = y + 1.0
                world.st["submerged"] = False

        world.on_control = swim
        _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)
        self.assertLess(world.st["pos"][0] + world.st["pos"][2], start[0] + start[2])
        self.assertTrue(world.st["submerged"])
        ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=4), ex)

        self.assertFalse(ok)  # Air reached, not dry land.
        self.assertFalse(world.st["submerged"])

    def test_stalled_submerged_spawn_swim_reverses_then_tries_tangent(self) -> None:
        world = EscapeWorld(pos=(0.5, 61.2, 0.5), in_water=True, submerged=True)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 70, 32])
        # The first burst advances 0.2 horizontally despite gaining height.
        world.on_control = lambda req: (
            world.st.update(pos=[0.5, 61.7, 0.7]) if req.get("forward") else None
        )
        _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)
        world.on_control = None  # The first retreat heading stalls too.
        _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)
        world.on_control = lambda req: _swim_one_block(world, req) if req.get("forward") else None
        _drive_result(escape_water_to_shore(ex, state, max_steps=2), ex)

        toward, reverse, _ = (r["yaw"] for r in world.control_requests if r.get("forward"))
        self.assertGreater(-math.cos(toward), 0.9)
        self.assertGreater(math.cos(reverse), 0.9)
        self.assertAlmostEqual(world.st["pos"][2], 0.7)
        self.assertAlmostEqual(abs(world.st["pos"][0] - 0.5), 1.0)

    def test_high_near_spawn_turns_swimmer_away_even_without_submerged_flag(self) -> None:
        world = EscapeWorld(pos=(-0.5, 61.2, -0.5), in_water=True)
        world.on_control = lambda req: _swim_one_block(world, req)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0])

        _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        x, _, z = world.st["pos"]
        self.assertLess(x + z, -1.0)

    def test_open_water_detours_when_current_carries_bot_away_from_spawn(self) -> None:
        world = EscapeWorld(in_water=True)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 70, 32])
        world.on_control = lambda _: world.st.update(pos=[0.5, 64.0, -0.5])
        _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        world.on_control = lambda req: _swim_one_block(world, req)
        _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        self.assertGreater(abs(world.st["pos"][0] - 0.5), 0.5)
        self.assertGreater(world.st["pos"][2], 0)

    def test_open_water_uses_radar_dry_shore_not_nearer_submerged_sand(self) -> None:
        blocks = {(0, 63, -8): "sand", (0, 64, -8): "water", (0, 63, 12): "sand"}
        world = EscapeWorld(blocks=blocks, in_water=True)
        world.find_blocks_reply = {"blocks": [
            {"name": "sand", "pos": [0, 63, -8]},
            {"name": "sand", "pos": [0, 63, 12]},
        ]}
        world.on_control = lambda req: _swim_one_block(world, req)
        world.on_move = lambda _: world.st.update(in_water=False)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 70, -32])

        ok, _ = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertTrue(ok)
        self.assertGreaterEqual(world.st["pos"][2], 12)
        self.assertTrue(world.control_requests)
        self.assertEqual([req["pos"] for req in world.move_requests], [[0.5, 64.0, 12.5]])

    def test_critical_never_fake_complete_while_still_in_water(self) -> None:
        # 即使 move_to 到达目标格但服务端仍回报 in_water=True，也绝对不能返回 True
        blocks = {
            (0, 63, 0): "stone",
            (0, 64, 0): "water",
            (1, 63, 0): "stone",
            (1, 64, 0): "air",
            (1, 65, 0): "air",
        }
        world = EscapeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, in_water=True, submerged=False)
        ex, state = world.session()

        ok, steps = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertFalse(ok)
        self.assertEqual([s["pos"] for s in steps if s["op"] == "move_to"], [[1.5, 64.0, 0.5]])
        self.assertTrue(world.st["in_water"])
        self.assertFalse(any(s.get("reason") in {"shore_slide", "shore_tangent"} for s in steps))

    def test_control_unsupported_api_and_missing_method_handled_gracefully(self) -> None:
        blocks = _basin_blocks(0, 64, 0, depth=2, radius=0)

        # Case 1: control 抛出 unsupported_api
        world1 = EscapeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, in_water=True, submerged=False)

        def raise_unsupported(_req):
            raise ApiError("unsupported_api", "no control")

        world1.on_control = raise_unsupported
        ex1, state1 = world1.session()
        ok1, steps1 = _drive_result(escape_water_to_shore(ex1, state1, max_steps=3), ex1)
        self.assertFalse(ok1)
        self.assertEqual(steps1[0]["error_code"], "unsupported_api")

        # Case 2: 基类 GridWorld 根本没有 control 属性（触发 AttributeError）
        world2 = GridWorld(pos=(0.5, 64.0, 0.5), blocks=blocks)
        world2.st.update({"in_water": True, "submerged": False})
        ex2, state2 = world2.session()
        ok2, steps2 = _drive_result(escape_water_to_shore(ex2, state2, max_steps=2), ex2)
        self.assertFalse(ok2)
        self.assertEqual(steps2[0]["error_code"], "unsupported_api")

    def test_hazard_surface_and_escape_water_intents(self) -> None:
        blocks = {
            (0, 63, 0): "stone",
            (0, 64, 0): "water",
            (1, 63, 0): "dirt",
            (1, 64, 0): "air",
            (1, 65, 0): "air",
        }
        for intent in ("surface", "escape_water"):
            with self.subTest(intent=intent):
                world = EscapeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, in_water=True)
                world.on_move = lambda _: world.st.update({"in_water": False})
                ex, state = world.session()

                ok, _ = _drive_result(escape_hazard_step(ex, state, intent), ex)

                self.assertTrue(ok)
                self.assertEqual(ex.acts, ["move_to"])

    def test_hazard_surface_continues_to_shore_after_only_head_leaves_water(self) -> None:
        blocks = {(x, y, 0): "water" for x in range(3) for y in range(60, 63)}
        blocks[(3, 62, 0)] = "stone"
        world = EscapeWorld(pos=(0.5, 61.0, 0.5), blocks=blocks, in_water=True, submerged=True)
        world.st.update(on_ground=False)
        ex, state = world.session()
        state.terrain_view = SimpleNamespace(
            prefetch_names=lambda cells: {cell: blocks.get(cell, "air") for cell in cells},
        )

        def surface(req):
            self.assertTrue(req.get("jump"))
            self.assertFalse(req.get("forward"))
            world.st.update(pos=[0.5, 62.8, 0.5], submerged=False)

        world.on_control = surface
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)

        ok, _ = _drive_result(escape_hazard_step(ex, state, "surface"), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["control", "move_to"])
        self.assertEqual(state.pos, [3.5, 63.0, 0.5])
        self.assertIs(state.st["in_water"], False)
        self.assertIs(state.st["submerged"], False)

    def test_hazard_flee_move_away_and_sprint_fallback(self) -> None:
        # Case 1: 正常向远离僵尸方向 move_to
        world1 = EscapeWorld(
            pos=(0.5, 64.0, 0.5),
            nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 3.5], "dist": 3.0},
        )
        ex1, state1 = world1.session()

        ok1, steps1 = _drive_result(escape_hazard_step(ex1, state1, "flee"), ex1)

        self.assertTrue(ok1)
        self.assertEqual(ex1.acts, ["move_to"])
        self.assertLess(steps1[0]["pos"][2], 0.5)
        self.assertEqual(world1.move_requests[0]["rng"], 2)
        self.assertEqual(world1.move_requests[0]["timeout"], 2.2)

        # Case 2: move_to 寻路失败 -> yield error rec 后转入 control(forward=True, sprint=True, jump=True, yaw=..., ms=800)
        world2 = EscapeWorld(
            pos=(0.5, 64.0, 0.5),
            nearest_hostile={"name": "zombie", "pos": [-2.5, 64.0, 0.5], "dist": 3.0},
        )
        world2.on_move = lambda _: (_ for _ in ()).throw(ApiError("stalled", "stuck"))
        world2.on_control = lambda _: world2.st.update({
            "pos": [8.5, 64.0, 0.5],
            "nearest_hostile": {"name": "zombie", "pos": [-2.5, 64.0, 0.5], "dist": 11.0},
        })
        ex2, state2 = world2.session()

        ok2, steps2 = _drive_result(escape_hazard_step(ex2, state2, "flee"), ex2)

        self.assertTrue(ok2)
        self.assertEqual(ex2.acts, ["move_to", "control"])
        self.assertEqual(steps2[0]["error_code"], "stalled")
        req = world2.control_requests[0]
        self.assertTrue(req["forward"])
        self.assertTrue(req["sprint"])
        self.assertTrue(req["jump"])
        self.assertEqual(req["ms"], 800)
        # 敌人在 -X，逃离方向为 +X，Mineflayer yaw = atan2(-1, 0) = -pi/2
        self.assertAlmostEqual(req["yaw"], -math.pi / 2, places=5)

    def test_unknown_intent_and_preemption_re_raise(self) -> None:
        world = EscapeWorld(pos=(0.5, 64.0, 0.5), in_water=True)
        ex, state = world.session()

        ok_unknown, steps_unknown = _drive_result(escape_hazard_step(ex, state, "fly_away"), ex)
        self.assertFalse(ok_unknown)
        self.assertEqual(steps_unknown, [])

        # 安全抢占 Replan 绝不可被吞掉
        world.on_control = lambda _: (_ for _ in ()).throw(Replan("动作被安全层抢占: escape_lava"))
        with self.assertRaises(Replan):
            _drive_result(escape_water_to_shore(ex, state), ex)


class TestWaterSafetyDispatch(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_voxel_caches()
        self.addCleanup(reset_all_voxel_caches)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def assert_escape(self, choice: PlanDecision | None, intent: str = "surface") -> None:
        self.assertIsNotNone(choice)
        self.assertTrue(choice.safety_escape)
        self.assertIsInstance(choice.skill, EmergencyEscape)
        self.assertEqual(choice.skill.args["intent"], intent)

    def test_oxygen_surface_requires_submersion_or_observed_water_at_the_head(self) -> None:
        head = (-1, 56, -1)  # Floor of y+1.6, not y+1.62 or a truncation of negative x/z.
        for wet, submerged, oxygen, block, escape in (
            (False, False, 2, "water", False),
            (True, False, 6, "air", False),
            (True, False, 6, "ice", False),
            (True, False, 6, {}, False),
            (True, False, 6, None, False),
            (True, False, 6.1, "water", False),
            (True, False, 6, "minecraft:flowing_water", True),
            (True, True, 20, None, True),
        ):
            world = EscapeWorld(
                pos=(-0.1, 55.39, -0.1), in_water=wet, submerged=submerged,
                blocks={head: block, (-1, 57, -1): "air"},
            )
            world.st.update(is_day=True, oxygen=oxygen, food=9)
            _, state = world.session()
            planner = CampaignPlanner(ledger=(), read_block=world.get_block)
            for raw in (None, "surface", {"kind": "surface", "severity": "urgent", "why": "旧氧量"}):
                with self.subTest(wet=wet, submerged=submerged, oxygen=oxygen, block=block, raw=raw):
                    state.safety_intent = raw
                    self.assertEqual(_is_urgent_escape_hazard(state, read_block=world.get_block), escape)
                    choice = planner.rules.choose_urgent_survival_or_safe_mode(state)
                    if escape:
                        self.assert_escape(choice)
                    else:
                        self.assertIsNone(choice)

    def test_dry_oxygen_or_monitor_surface_intent_does_not_open_the_start_gate(self) -> None:
        world = EscapeWorld()
        _, state = world.session()
        for oxygen in (2, 20):
            world.st.update(oxygen=oxygen, air=oxygen, breath=oxygen)
            state.set_status(world.status())
            for intent in (None, "surface", {"kind": "surface", "severity": "urgent"}):
                with self.subTest(oxygen=oxygen, intent=intent):
                    state.safety_intent = intent
                    self.assertTrue(EmergencyEscape.blocked(state))
                    self.assertFalse(EmergencyEscape(intent="surface").can_start(state))

    def test_night_surface_requires_landing_when_already_afloat(self) -> None:
        for error in ("path_not_found", "timeout", None):
            with self.subTest(error=error):
                blocks = _basin_blocks()
                _normal_shore(blocks)
                world = EscapeWorld(blocks=blocks, in_water=True, submerged=False)
                world.st.update(is_day=False, on_ground=False)

                def approach(_dest):
                    if error is not None:
                        raise ApiError(error, "shore unreachable")
                    world.st.update(in_water=False, on_ground=True)

                world.on_move = approach
                ex, state = world.session()
                skill = EmergencyEscape(intent="surface")
                if error is not None:
                    with self.assertRaisesRegex(Replan, "^登岸未完成：仍处于水中$"):
                        drive(skill, ex, state)
                    self.assertTrue(skill.verify_done(state))
                else:
                    drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")
                self.assertTrue(world.move_requests)

    def test_night_ocean_surface_keeps_swimming_in_same_dispatch_until_landing(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-6, 7) for y in range(59, 63) for z in range(-19, 7)}
        blocks.update({(x, 62, z): "stone" for x in range(-2, 3) for z in (-21, -20)})
        world = EscapeWorld(pos=(0.5, 63.0, -19.5), blocks=blocks)
        world.st.update(is_day=False)
        ex, state = world.session()
        state.terrain_view = SimpleNamespace(
            prefetch_names=lambda cells: {cell: blocks.get(cell, "air") for cell in cells},
        )
        world.st.update(pos=[0.5, 61.0, 0.5], on_ground=False, in_water=True, submerged=True)
        state.set_status(world.status())
        state.last_hurt_at = time.monotonic()
        state.last_hurt_info = {"source": "drown"}
        swims = 0

        def swim(req):
            nonlocal swims
            if req.get("forward"):
                swims += 1
                _swim_one_block(world, req)
            submerged = req.get("forward") and swims == 4
            world.st.update(submerged=bool(submerged), in_water=not (req.get("forward") and swims == 6))
            world.st["pos"][1] = 61.0 if submerged else 62.8

        world.on_control = swim
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)

        skill = EmergencyEscape(intent="surface")
        drive(skill, ex, state)

        self.assertFalse(world.control_requests[0].get("forward"))
        self.assertGreater(swims, 10)
        self.assertLess(state.pos[2], -18)
        self.assertFalse(state.st["in_water"])
        self.assertEqual(skill.verify_done(state), "")

    def test_night_ocean_surface_does_not_complete_at_air_without_landing(self) -> None:
        blocks = {(x, y, z): "water" for x in range(-5, 6) for y in range(59, 63) for z in range(-5, 6)}
        # A remembered shore selects C-733's swim; C-730 still handles unknown shores.
        blocks[(0, 62, -19)] = "stone"
        world = EscapeWorld(pos=(0.5, 63.0, -18.5), blocks=blocks)
        world.st.update(is_day=False)
        ex, state = world.session()
        world.st.update(pos=[0.5, 61.0, 0.5], on_ground=False, in_water=True, submerged=True)
        state.set_status(world.status())
        state.terrain_view = SimpleNamespace(
            prefetch_names=lambda cells: {cell: blocks.get(cell, "air") for cell in cells},
        )
        world.on_control = lambda _: world.st.update(pos=[0.5, 62.8, 0.5], submerged=False)

        with self.assertRaisesRegex(Replan, "登岸未完成"):
            drive(EmergencyEscape(intent="surface"), ex, state)

        self.assertTrue(any(req.get("forward") for req in world.control_requests))
        self.assertFalse(state.st["submerged"])
        self.assertTrue(state.st["in_water"])

    def test_cooling_ocean_repeat_requires_horizontal_progress(self) -> None:
        x, z = 25611.4, -25578.0
        for swimmer_moves in (True, False):
            with self.subTest(swimmer_moves=swimmer_moves):
                blocks = {(a, y, b): "water" for a in range(25605, 25620)
                          for y in range(56, 63) for b in range(-25584, -25571)}
                world = EscapeWorld(pos=(x, 62.2, z), blocks=blocks, in_water=True)
                world.st.update(is_day=False, on_ground=False, oxygen=20)
                ex, state = world.session()
                state.terrain_view = SimpleNamespace(
                    prefetch_names=lambda cells: {cell: blocks.get(cell, "air") for cell in cells},
                )
                memo_for(state).set_spawn([25626, 63, -25579])

                def resubmerge():
                    world.st["pos"][1] = 60.8  # Below the C-852 breathable swell band.
                    world.st["submerged"] = True
                    state.set_status(world.status())
                    world.control_requests.clear()

                def control(req):
                    self.assertTrue(req.get("jump"))
                    if req.get("forward") and swimmer_moves:
                        _swim_one_block(world, req)
                    world.st["pos"][1] = 62.2
                    world.st["submerged"] = False

                world.on_control = control
                with patch("mcagent.skills.escape.time.monotonic", return_value=100.0) as clock:
                    # Two real shore misses arm C-730; don't mock away C-852's submerged check.
                    for _ in range(2):
                        self.assertFalse(_drive_result(escape_water_to_shore(
                            ex, state, max_steps=1, stop_at_open_water=True,
                        ), ex)[0])
                    self.assertTrue(open_water_surface_cooling(state, state.snapshot()))
                    resubmerge()
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(EmergencyEscape(intent="surface"), ex, state)
                    first, = world.control_requests
                    self.assertFalse(first.get("forward"))

                    clock.return_value = 103.0
                    resubmerge()
                    if swimmer_moves:
                        drive(EmergencyEscape(intent="surface"), ex, state)
                        self.assertGreater(state.pos[0], x)  # Toward the observed spawn bearing.
                        self.assertGreaterEqual(math.hypot(state.pos[0] - x, state.pos[2] - z), 2)
                    else:
                        with self.assertRaisesRegex(Replan, "上浮未完成：.*水平移离"):
                            drive(EmergencyEscape(intent="surface"), ex, state)
                        self.assertEqual(state.pos[::2], [x, z])
                    vertical, *directed = world.control_requests
                    self.assertFalse(vertical.get("forward"))
                    self.assertTrue(directed[0].get("forward"))
                    self.assertLessEqual(len(directed), 3)
                    self.assertFalse(state.st["submerged"])

                    clock.return_value = 106.0 if swimmer_moves else 134.0
                    self.assertTrue(open_water_surface_cooling(state, state.snapshot()))
                    resubmerge()
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(EmergencyEscape(intent="surface"), ex, state)
                    first, = world.control_requests
                    self.assertFalse(first.get("forward"))  # A new location or an expired 30 s window.

    def test_surface_can_finish_with_air_after_entering_with_wet_head(self) -> None:
        for reported_submerged in (True, False):
            with self.subTest(reported_submerged=reported_submerged):
                world = EscapeWorld(
                    pos=(0.5, 55.0, 0.5), blocks=_basin_blocks(0, 55, 0, depth=2, radius=0),
                    in_water=True, submerged=reported_submerged,
                )
                world.st.update(on_ground=False, oxygen=4)
                world.on_control = lambda _: world.st.update(pos=[0.5, 56.0, 0.5], submerged=False)
                ex, state = world.session()
                skill = EmergencyEscape(intent="surface")
                drive(skill, ex, state)
                self.assertTrue(state.snapshot()["in_water"])
                self.assertEqual(skill.verify_done(state), "")

    def test_emergency_surface_breathes_at_steep_bank_before_pathfinding(self) -> None:
        world = _river_bank_world()
        world.blocks[(-25600, 60, 15390)] = "stone"  # Dry feet are two cells above the starting feet.
        world.blocks[(-25598, 59, 15391)] = "granite"  # The logged bank had rock under the dirt.

        def rise(req):
            if len(world.control_requests) == 1 and req.get("jump"):
                self.assertFalse(any(req.get(key) for key in ("forward", "back", "left", "right")))
                world.st.update(pos=[-25597.4, 60.2, 15390.7], submerged=False)

        world.on_control = rise
        world.on_move = _unreachable_shore
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")

        steps = drive(skill, ex, state)

        self.assertEqual(steps[0]["op"], "control")
        self.assertTrue(world.control_requests[0]["jump"])
        self.assertTrue(state.snapshot()["in_water"])
        self.assertEqual(skill.verify_done(state), "")

    def test_surface_completion_uses_fresh_geometry_not_oxygen(self) -> None:
        world = EscapeWorld(
            pos=(0.5, 55.0, 0.5), blocks=_basin_blocks(0, 55, 0, depth=2, radius=0),
            in_water=True, submerged=True,
        )
        world.st["on_ground"] = False
        world.on_control = lambda _: world.st.update(pos=[0.5, 56.0, 0.5], submerged=False)
        ex, state = world.session()
        with patch("mcagent.skills.safety_escape.get_block_snapshot", wraps=get_block_snapshot) as read:
            skill = EmergencyEscape(intent="surface")
            drive(skill, ex, state)

            for wet, submerged, y, head, oxygen, complete in (
                (False, False, 55.0, None, 1, True),
                (True, False, 55.0, "air", 1, True),
                (True, False, 55.0, "water", 20, False),
                (True, False, 55.0, None, 20, False),
                (True, False, 62.199, None, 20, False),
                (True, False, 62.2, None, 1, True),
                (True, False, 64.0, "minecraft:seagrass", 1, False),
                (True, False, 64.0, {"name": "oak_slab", "properties": {"waterlogged": "true"}}, 20, False),
                (False, False, 64.0, "water", 20, False),
                (True, True, 64.0, "air", 20, False),
            ):
                with self.subTest(wet=wet, submerged=submerged, y=y, head=head, oxygen=oxygen):
                    cell = (0, math.floor(y + 1.6), 0)
                    world.blocks[cell] = head
                    world.st.update(pos=[0.5, y, 0.5], in_water=wet, submerged=submerged, oxygen=oxygen)
                    state.set_status(world.status())
                    read.reset_mock()
                    self.assertEqual(skill.verify_done(state) == "", complete)
                    if submerged:
                        read.assert_not_called()
                    else:
                        read.assert_called_once_with(world, cell, force=True)

    def test_surface_verifier_requires_an_observed_wet_start(self) -> None:
        world = EscapeWorld(pos=(0.5, 64.0, 0.5), in_water=True)
        _, state = world.session()
        skill = EmergencyEscape(intent="surface")
        self.assertTrue(skill.verify_done(state))
        state.set_status({**state.snapshot(), "in_water": False})
        self.assertTrue(skill.verify_done(state))

    def test_surface_geometry_propagates_fatal_api_errors(self) -> None:
        blocks = _basin_blocks()
        _normal_shore(blocks)
        world = EscapeWorld(blocks=blocks, in_water=True)
        world.st["on_ground"] = False
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state = world.session()
        skill = EmergencyEscape(intent="surface")
        drive(skill, ex, state)
        fatal = ApiError("unauthorized")
        with patch.object(world, "get_block", side_effect=fatal) as read:
            with self.assertRaises(ApiError) as caught:
                skill.verify_done(state)
            self.assertIs(caught.exception, fatal)
            state.set_status({**state.snapshot(), "in_water": True, "oxygen": 6, "is_day": True})
            planner = CampaignPlanner(ledger=(), read_block=read)
            with self.assertRaises(ApiError) as caught:
                planner.rules.choose_urgent_survival_or_safe_mode(state)
            self.assertIs(caught.exception, fatal)

    def assert_surface_deferred(self, choice: PlanDecision) -> None:
        self.assertIsNone(choice.skill)
        self.assertTrue(choice.safety_escape)

    def test_night_or_distant_hostile_share_increasing_shore_retry_delays(self) -> None:
        for daytime, hostile in ((False, None), (True, {"name": "zombie", "dist": 15.0})):
            now = 99.0
            with (self.subTest(daytime=daytime), patch.dict(_COOLDOWN, clear=True),
                  patch("mcagent.skills.base.time.time", lambda: now)):
                world = EscapeWorld(pos=(0.5, 62.4, 0.5), in_water=True, nearest_hostile=hostile)
                world.st.update(is_day=daytime, oxygen=7, on_ground=False)
                _, state = world.session()
                planner = CampaignPlanner(read_block=world.get_block, clock=lambda: now)
                first = planner.select(state, [])
                self.assert_escape(first)
                first.skill.mark_failed()
                self.assert_surface_deferred(planner.select(state, []))
                now = 100.0
                tactical = planner.rules.for_objective("prep_wood")
                self.assert_escape(tactical.choose_for_objective(state))
                self.assert_surface_deferred(planner.select(state, []))

                # Briefly leaving the water in midair and drifting within the cell don't reset it.
                world.st.update(in_water=False)
                state.set_status(world.status())
                planner.select(state, [])
                world.st.update(in_water=True, pos=[0.9, 62.4, 0.5])
                state.set_status(world.status())
                now = 119.99
                self.assert_surface_deferred(planner.select(state, []))
                now = 120.0
                self.assert_escape(planner.select(state, []))

                # Only one try is released. Each new delay starts after the skill returns.
                for elapsed, delay in ((5, 60), (8, 180), (5, 180)):
                    now += elapsed
                    self.assert_surface_deferred(planner.select(state, []))
                    now += delay - 0.25
                    self.assert_surface_deferred(tactical.choose_for_objective(state))
                    now += 0.25
                    self.assert_escape(planner.select(state, []))

    def test_urgent_hazards_bypass_floating_cooldown_and_new_episodes_reset_it(self) -> None:
        for changed, expected in (
            ({"oxygen": 6}, "surface"),
            ({"in_lava": True}, "douse"),
            ({"nearest_hostile": {"name": "creeper", "dist": 2.0}}, "flee"),
            ({"hurt": "arrow"}, "surface"),
            ({"hurt": "in_wall"}, "surface"),
            ({"submerged": True}, "surface"),
            ({"in_water": False, "on_ground": True}, None),
            ({"dimension": "the_nether"}, "surface"),
            ({"pos": [-0.1, 62.4, 0.5]}, "surface"),
        ):
            with self.subTest(changed=changed):
                world = EscapeWorld(
                    pos=(0.5, 62.4, 0.5), in_water=True, blocks={(0, 64, 0): "water"},
                )
                world.st.update(is_day=False, oxygen=7, on_ground=False, dimension="overworld")
                _, state = world.session()
                state.drain(world)  # Synchronize history before injecting a fresh hurt.
                planner = CampaignPlanner(ledger=(), read_block=world.get_block, clock=lambda: 100.0)
                for _ in range(2):
                    self.assert_escape(planner.select(state, []))
                self.assert_surface_deferred(planner.select(state, []))

                world.st.update({key: value for key, value in changed.items() if key != "hurt"})
                state.set_status(world.status())
                if "hurt" in changed:
                    event = {"seq": 1, "type": "hurt", "source": changed["hurt"], "health": 19, "damage": 1}
                    with patch.object(world, "events", return_value={"events": [event], "last_seq": 1}):
                        state.drain(world)
                choice = planner.rules.choose_urgent_survival_or_safe_mode(state)
                if expected is not None:
                    self.assert_escape(choice, expected)

                if changed.keys() & {"submerged", "in_water", "dimension", "pos"}:
                    world.st.update(in_water=True, submerged=False, on_ground=False)
                    state.set_status(world.status())
                    self.assert_escape(planner.select(state, []))


if __name__ == "__main__":
    unittest.main()
