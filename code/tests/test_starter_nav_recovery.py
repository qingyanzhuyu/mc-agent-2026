"""starter_skills 与 nav 模块在积雪平原（snowy plains）、移动卡顿（stalled）及地形脱困单测。

覆盖契约：
1. is_clear_space 与 ScoutIsland 头顶净空检查（包含薄雪 layers=1/2 与短草短干草等无害植被）；
2. ScoutIsland 与 GatherWood 遭遇 stalled 时的 nav.recover_move 现场脱困与单次上限防死循环；
3. ScoutIsland 结合 nav.breach_1x2、nav.step_up_1x2、nav.sneak_bridge 与 not cands 的 L2 逃逸（含 unmocked 与 mock-wrapped 确定性测试）；
4. CraftGear 与 MineStone 捕获 stalled 并正确回退（换工作台/换石头）；
5. 木镐达到升级门槛时原地换镐、空合成回执重试，以及石斧的回收和补木用途。
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Iterator, Optional, Sequence
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import reset_world_memo
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import (
    KNOWN_TABLES,
    PROTECTED_ZONES,
    VISITED_ANCHORS,
    _is_protected,
    has_known_table,
)
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills import camp_base, nav, spawn_shelter, t2_workstations
from mcagent.skills.base import _COOLDOWN, failure, rec
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.items import AIR, NAV_FAIL_CODES, is_clear_space
from mcagent.skills.reach_check import move_or_fallback
from mcagent.skills.recipes import craft_recipe, craft_window_backoff_reason
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld
from tests.test_spawn_shelter_exit import _ExitWorld
from tests.test_sprint1_camp_base import CampGridWorld


class NavRecoverySkillWorld(RichGridWorld):
    """支持方块属性、move_to 故障注入与位置变动的离线单测夹具。"""

    def __init__(
        self,
        *,
        pos=(0.5, 64.0, 0.5),
        blocks=None,
        block_properties=None,
        items=None,
        move_failures=None,
        move_handler=None,
        keep_inventory: bool = True,
    ):
        super().__init__(pos=pos, blocks=blocks, items=items, keep_inventory=keep_inventory)
        self.block_properties: dict[tuple[int, int, int], dict] = {}
        if block_properties:
            for k, v in block_properties.items():
                self.block_properties[self._norm_coord(k)] = dict(v)
        self.move_failures: dict[tuple, Any] = {}
        if move_failures:
            for k, v in move_failures.items():
                if isinstance(k, (tuple, list)):
                    self.move_failures[tuple(k)] = v
                else:
                    self.move_failures[k] = v
        self.move_handler: Optional[Callable] = move_handler
        self.move_count = 0

    @staticmethod
    def _norm_coord(pos: Sequence[float]) -> tuple[int, int, int]:
        return (int(math.floor(pos[0])), int(math.floor(pos[1])), int(math.floor(pos[2])))

    @staticmethod
    def _int_coord(pos: Sequence[float]) -> tuple[int, int, int]:
        return (int(pos[0]), int(pos[1]), int(pos[2]))

    def get_block(self, pos, *, use_cache=True) -> dict:
        k = tuple(pos)
        norm_k = self._norm_coord(pos)
        int_k = self._int_coord(pos)

        name = self.blocks.get(k)
        if name is None:
            name = self.blocks.get(norm_k)
        if name is None:
            name = self.blocks.get(int_k, "air")

        props = self.block_properties.get(k)
        if props is None:
            props = self.block_properties.get(norm_k)
        if props is None:
            props = self.block_properties.get(int_k)

        res = {"name": name}
        if props is not None:
            res["properties"] = dict(props)
        return res

    def dig(self, pos, collect=True, *, stop_on=None) -> dict:
        k = tuple(pos)
        norm_k = self._norm_coord(pos)
        int_k = self._int_coord(pos)

        self.block_properties.pop(k, None)
        self.block_properties.pop(norm_k, None)
        self.block_properties.pop(int_k, None)

        if k not in self.blocks:
            if norm_k in self.blocks:
                self.blocks[k] = self.blocks.pop(norm_k)
            elif int_k in self.blocks:
                self.blocks[k] = self.blocks.pop(int_k)

        return super().dig(pos, collect=collect, stop_on=stop_on)

    def place(self, item, pos=None, *, stop_on=None) -> dict:
        if pos is None:
            ix, iy, iz = self._norm_coord(self.st["pos"])
            for dx, dz in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                cand = (ix + dx, iy, iz + dz)
                if cand not in self.blocks or self.blocks[cand] == "air":
                    pos = list(cand)
                    break
            if pos is None:
                pos = [ix + 1, iy, iz]
        return super().place(item, pos=pos, stop_on=stop_on)

    def move_to(
        self,
        x=None,
        z=None,
        y=None,
        entity_id=None,
        rng=1,
        pos=None,
        timeout=None,
        *,
        stop_on=None,
    ) -> dict:
        self.move_count += 1
        dest = [float(v) for v in pos] if pos is not None else [
            float(x),
            float(self.st["pos"][1] if y is None else y),
            float(z),
        ]

        if self.move_handler is not None:
            res = self.move_handler(dest, rng=rng, move_count=self.move_count)
            if res is not None:
                return res

        k = tuple(dest)
        norm_k = self._norm_coord(dest)
        int_k = self._int_coord(dest)

        err = (
            self.move_failures.get(k)
            or self.move_failures.get(norm_k)
            or self.move_failures.get(int_k)
            or self.move_failures.get("*")
        )
        if isinstance(err, list):
            err = err.pop(0) if err else None
        elif callable(err):
            err = err(dest)

        if err:
            self.calls.append(("move_to", {"pos": list(dest), "x": x, "y": y, "z": z}))
            raise ApiError(err, f"injected navigation failure: {err}")

        return super().move_to(
            x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on
        )


class SnowyPlainsScoutHeadroomTests(unittest.TestCase):
    """验证积雪平原地形下 ScoutIsland 的头顶净空检查（is_clear_space）。"""

    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        VISITED_ANCHORS.clear()
        KNOWN_TABLES.clear()
        PROTECTED_ZONES.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()
        VISITED_ANCHORS.clear()

    def test_is_clear_space_contract(self):
        # 常见空气与无害地被植物
        self.assertTrue(is_clear_space("air"))
        self.assertTrue(is_clear_space({"name": "air"}))
        self.assertTrue(is_clear_space("short_grass"))
        self.assertTrue(is_clear_space({"name": "short_grass"}))
        self.assertTrue(is_clear_space("fern"))
        self.assertTrue(is_clear_space("leaf_litter"))

        # 薄雪 layers <= 2：支持 int 1 和 2
        self.assertTrue(is_clear_space({"name": "snow", "properties": {"layers": 1}}))
        self.assertTrue(is_clear_space({"name": "snow", "properties": {"layers": 2}}))

        # 厚雪 layers >= 3
        self.assertFalse(is_clear_space({"name": "snow", "properties": {"layers": 3}}))
        self.assertFalse(is_clear_space({"name": "snow", "properties": {"layers": 4}}))

        # 树叶、水与实体硬块不可作为头顶净空
        self.assertFalse(is_clear_space("oak_leaves"))
        self.assertFalse(is_clear_space({"name": "oak_leaves"}))
        self.assertFalse(is_clear_space("water"))
        self.assertFalse(is_clear_space({"name": "water"}))
        self.assertFalse(is_clear_space("stone"))

    def test_scout_island_snowy_plains_thin_snow_and_short_grass_candidates(self):
        # 生成 16 个互隔 >=3 格、距离 (0.5, 64.0, 0.5) 在 5~28 格范围内的 grass_block 候选点
        blocks = {}
        props = {}
        for i in range(16):
            angle = 2.0 * math.pi * i / 16.0
            bx = int(round(14.0 * math.cos(angle)))
            bz = int(round(14.0 * math.sin(angle)))
            blocks[(bx, 63, bz)] = "grass_block"

            # 头顶 dy=1 覆盖 thin snow (layers=1 或 layers=2) 或 short_grass
            if i % 3 == 0:
                blocks[(bx, 64, bz)] = "snow"
                props[(bx, 64, bz)] = {"layers": 1}
            elif i % 3 == 1:
                blocks[(bx, 64, bz)] = "snow"
                props[(bx, 64, bz)] = {"layers": 2}
            else:
                blocks[(bx, 64, bz)] = "short_grass"
            # dy=2 保持空气

        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            block_properties=props,
        )
        ex, state = world.session()

        steps = drive(make("scout_island", {"radius": 32}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to"])
        self.assertEqual(len(VISITED_ANCHORS), 1)
        self.assertEqual(ex.acts, ["move_to"])

    def test_scout_island_skips_thick_snow_leaves_and_water_headroom(self):
        # 安排 5 个被阻挡的候选点和 1 个合法的薄雪候选点
        blocks = {
            (20, 63, 0): "grass_block",  # 候选项1：dy=1 为 4 层厚雪
            (20, 64, 0): "snow",
            (16, 63, 0): "grass_block",  # 候选项2：dy=1 为 3 层厚雪
            (16, 64, 0): "snow",
            (12, 63, 0): "grass_block",  # 候选项3：dy=1 为橡木树叶
            (12, 64, 0): "oak_leaves",
            (-16, 63, 0): "grass_block",  # 候选项4：dy=1 为水
            (-16, 64, 0): "water",
            (0, 63, 14): "grass_block",  # 候选项5：dy=1 为草但 dy=2 为橡木树叶
            (0, 64, 14): "short_grass",
            (0, 65, 14): "oak_leaves",
            (0, 63, -10): "grass_block",  # 候选项6（唯一合法）：dy=1 薄雪(layers=2)，dy=2 空气
            (0, 64, -10): "snow",
        }
        props = {
            (20, 64, 0): {"layers": 4},
            (16, 64, 0): {"layers": 3},
            (0, 64, -10): {"layers": 2},
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            block_properties=props,
        )
        ex, state = world.session()

        steps = drive(make("scout_island", {"radius": 32}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to"])
        self.assertEqual(steps[0]["pos"], [0.5, 64.0, -9.5])
        self.assertEqual(VISITED_ANCHORS, [(0.5, -9.5)])


class StalledNavRecoveryIntegrationTests(unittest.TestCase):
    """ScoutIsland 与 GatherWood 处理 stalled 时的 nav.recover_move 集成测试。"""

    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        VISITED_ANCHORS.clear()
        KNOWN_TABLES.clear()
        PROTECTED_ZONES.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()
        VISITED_ANCHORS.clear()

    def test_scout_island_stalled_snow_feet_unmocked_recover_move(self):
        """复现 ep-0010: bot 停在雪地 (-36.3, 71.0, 2.3)，脚底是 snow layers='1'，move_to 报错 stalled。"""
        blocks = {
            (-37, 70, 2): "grass_block",
            (-37, 71, 2): "snow",  # 脚下雪
            (-36, 70, 2): "grass_block",
            (-38, 70, 2): "grass_block",
            (-37, 70, 3): "grass_block",
            (-37, 70, 1): "grass_block",
            (-20, 70, 2): "grass_block",  # 远端探索候选
        }
        props = {
            (-37, 71, 2): {"layers": 1},
        }
        world = NavRecoverySkillWorld(
            pos=(-36.3, 71.0, 2.3),
            blocks=blocks,
            block_properties=props,
            move_failures={(-19.5, 71.0, 2.5): "stalled"},
        )
        ex, state = world.session()

        steps = drive(make("scout_island", {"radius": 32}), ex, state)
        self.assertGreaterEqual(len(steps), 2)
        # 第一步 move_to 汇报 stalled
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["error_code"], "stalled")
        # 成功脱困并登记 VISITED_ANCHORS
        self.assertEqual(len(VISITED_ANCHORS), 1)
        esc_x, esc_z = VISITED_ANCHORS[0]
        self.assertGreaterEqual(math.hypot(esc_x - (-36.3), esc_z - 2.3), 0.8)
        # 强化断言：确认脚下雪被成功挖掘清除
        self.assertIn(("dig", {"pos": [-37, 71, 2]}), world.calls)
        self.assertNotIn((-37, 71, 2), world.blocks)

    def test_gather_wood_stalled_unmocked_recover_move_and_retry(self):
        """GatherWood 移动前往原木遇到 stalled，脱困 >=0.8m 后不拉黑目标并重试成功砍伐。"""
        blocks = {
            (-37, 70, 2): "grass_block",
            (-37, 71, 2): "snow",
            (-36, 70, 2): "grass_block",
            (-38, 70, 2): "grass_block",
            (-37, 70, 3): "grass_block",
            (-37, 70, 1): "grass_block",
            (-28, 71, 2): "oak_log",  # 目标原木
        }
        props = {
            (-37, 71, 2): {"layers": 1},
        }
        # 第一次前往原木产生 stalled 错误，脱困重试时成功
        world = NavRecoverySkillWorld(
            pos=(-36.3, 71.0, 2.3),
            blocks=blocks,
            block_properties=props,
            move_failures={(-28.0, 71.0, 2.0): ["stalled"]},
        )
        ex, state = world.session()

        steps = drive(make("gather_wood", {"count": 1}), ex, state)
        ops = [s["op"] for s in steps]
        self.assertIn("move_to", ops)
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertIn("dig", ops)
        self.assertEqual(state.count("oak_log"), 1)
        # 目标未被 mark_unreachable 拉黑，而是成功砍伐后标为 depleted
        entry = memo_for(state)._entries.get(("overworld", "wood", (-28, 71, 2)))
        self.assertIsNotNone(entry)
        self.assertEqual(entry.status, "depleted")
        self.assertNotEqual(entry.status, "unreachable")
        self.assertEqual(entry.error_code, "")
        # 强化断言：确认脚下雪被清除
        self.assertIn(("dig", {"pos": [-37, 71, 2]}), world.calls)
        self.assertNotIn((-37, 71, 2), world.blocks)

    def test_gather_wood_stalled_recovery_bounded_to_once_per_run(self):
        """GatherWood 的 stalled 脱困每次 run() 最多触发一次；若重试依然 stalled 则拉黑并抛 Replan。"""
        blocks = {
            (0, 63, 0): "grass_block",
            (8, 64, 0): "oak_log",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            move_failures={(8.0, 64.0, 0.0): "stalled"},
        )
        ex, state = world.session()

        recovery_invocations = 0

        def dummy_recover(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            nonlocal recovery_invocations
            recovery_invocations += 1
            pos = [1.5, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=dummy_recover, create=True):
            with self.assertRaises(Replan):
                drive(make("gather_wood", {"count": 1}), ex, state)

        self.assertEqual(recovery_invocations, 1)
        self.assertTrue(memo_for(state).is_blocked((8, 64, 0), category="wood"))

    def test_gather_wood_stalled_recovery_fails_displacement_bound(self):
        """若 stalled 脱困位移不足 0.8m，不重试目标且立即将目标拉黑进台账。"""
        blocks = {
            (0, 63, 0): "grass_block",
            (8, 64, 0): "oak_log",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            move_failures={(8.0, 64.0, 0.0): "stalled"},
        )
        ex, state = world.session()

        def dummy_recover_stuck(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            pos = [0.6, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=dummy_recover_stuck, create=True):
            with self.assertRaises(Replan):
                drive(make("gather_wood", {"count": 1}), ex, state)

        self.assertTrue(memo_for(state).is_blocked((8, 64, 0), category="wood"))

    def test_gather_wood_path_not_found_never_invokes_recover_move(self):
        """path_not_found 失败直接拉黑目标，绝不调用 nav.recover_move。"""
        blocks = {
            (0, 63, 0): "grass_block",
            (8, 64, 0): "oak_log",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            move_failures={(8.0, 64.0, 0.0): "path_not_found"},
        )
        ex, state = world.session()

        with patch.object(nav, "recover_move", create=True) as mock_recover:
            with self.assertRaises(Replan):
                drive(make("gather_wood", {"count": 1}), ex, state)
            mock_recover.assert_not_called()

        self.assertTrue(memo_for(state).is_blocked((8, 64, 0), category="wood"))


class WoodSegmentFallbackTests(unittest.TestCase):
    def _approach(self, ex, state, target, *, opt_in=True):
        result = {}

        def flow():
            result.update((yield from move_or_fallback(
                ex, state, target, purpose="gather_wood", rng=1, timeout=8,
                allow_direct_after_segments=opt_in, shore_on_wet=False,
            )))

        drive(flow(), ex)
        return result

    def test_no_observed_waypoint_uses_one_bounded_gateway_move(self):
        target = (10.5, 60, 0.5)
        world = NavRecoverySkillWorld(blocks={(0, 63, 0): "grass_block", (10, 59, 0): "grass_block"})
        ex, state = world.session()
        now = 10.0

        def no_waypoint(*args, **kwargs):
            nonlocal now
            now += 3.0
            yield from ()
            raise nav.NoObservedWaypoint("分段无落脚点")

        with (patch.object(nav, "move_segmented", side_effect=no_waypoint),
              patch("mcagent.skills.reach_check.monotonic", side_effect=lambda: now),
              patch.object(world, "move_to", wraps=world.move_to) as move):
            result = self._approach(ex, state, target)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], list(target))
        move.assert_called_once_with(None, None, y=None, entity_id=None, rng=1, pos=list(target),
                                     stop_on=("hurt", "death"), timeout=5.0)

    def test_gateway_fallback_does_not_resend_a_recent_stall(self):
        target = (10.5, 60, 0.5)
        world = NavRecoverySkillWorld(blocks={(0, 63, 0): "grass_block", (10, 59, 0): "grass_block"})
        ex, state = world.session()
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            with self.assertRaises(Replan):
                ex.move_to(pos=target, retries=0)
            with patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("无落脚点")):
                result = self._approach(ex, state, target)
            move.assert_called_once()
        self.assertEqual(result["reason"], "unreachable_recent")

    def test_blocked_segment_does_not_bypass_dry_land_or_opt_in(self):
        for case, target, hazard, opt_in in (
            ("steep", (9, 57, 0), {}, True),
            ("steep past the long-move threshold", (12, 57, 0), {}, True),
            ("water target", (10, 60, 0), {(10, 60, 0): "water"}, True),
            ("water below target", (10, 60, 0), {(10, 59, 0): "water"}, True),
            ("lava below target", (10, 60, 0), {(10, 59, 0): "lava"}, True),
            ("no opt-in", (10, 60, 0), {}, False),
        ):
            with self.subTest(case=case):
                world = NavRecoverySkillWorld(blocks={
                    (0, 63, 0): "grass_block", (target[0], target[1] - 1, 0): "grass_block", **hazard,
                })
                ex, state = world.session()
                with patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("无干地落脚点")):
                    result = self._approach(ex, state, target, opt_in=opt_in)
                self.assertFalse(result["ok"], result)
                self.assertEqual(world.move_count, 0)

    def test_gather_wood_recovers_or_cools_tree_cluster_and_tries_next(self):
        for outcome in ("arrives", "path_not_found", "steep", "submerged", "across_water"):
            with self.subTest(outcome=outcome):
                y = 57 if outcome == "steep" else 60
                first, sibling, next_tree = (10, y, 0), (10, y, 1), (0, 60, 11)
                first_landing, next_landing = (9.5, y, 0.5), (0.5, 60, 10.5)
                requests = []

                def move(dest, **kwargs):
                    key = tuple(map(math.floor, dest))
                    requests.append(key)
                    if key == first and outcome == "path_not_found":
                        return None
                    self.assertIn(key, (first, next_tree))
                    landing = first_landing if key == first else next_landing
                    world.st["pos"] = list(landing)
                    return {"pos": list(landing)}

                blocks = {
                    (0, 63, 0): "grass_block", (9, y - 1, 0): "grass_block", (0, 59, 10): "grass_block",
                    **{tree: "oak_log" for tree in (first, sibling, next_tree)},
                    **{(x, h - 1, z): "grass_block" for x, h, z in (first, sibling, next_tree)},
                }
                if outcome == "submerged":
                    blocks[(10, y - 1, 0)] = "water"
                elif outcome == "across_water":
                    blocks[(4, 63, 0)] = "water"
                world = NavRecoverySkillWorld(
                    blocks=blocks, move_failures={first: "path_not_found"}, move_handler=move,
                )
                ex, state = world.session()
                drive(make("gather_wood", {"count": 1}), ex, state)
                self.assertEqual(state.count("oak_log"), 1)
                if outcome == "arrives":
                    self.assertEqual(requests, [first])
                    self.assertNotIn(first, world.blocks)
                else:
                    self.assertEqual(requests, [first, next_tree] if outcome == "path_not_found" else [next_tree])
                    self.assertNotIn(next_tree, world.blocks)
                    if outcome != "across_water":
                        self.assertTrue(memo_for(state).is_blocked(first, category="wood"))
                        self.assertTrue(voxel_cache_for(state).is_unreachable("gather_wood", sibling))


class _NearRetryExitWorld(_ExitWorld, RichGridWorld):
    """Door and passage fixture with the existing find_blocks implementation."""


class StarterNearRetryTests(unittest.TestCase):
    def setUp(self):
        for reset in (reset_world_memo, _COOLDOWN.clear, KNOWN_TABLES.clear,
                      PROTECTED_ZONES.clear, VISITED_ANCHORS.clear):
            reset()
            self.addCleanup(reset)

    def _refuge(self):
        world = _NearRetryExitWorld()
        bp = spawn_shelter.shelter_blueprint(0, 64, 0, direction=(-1, 0))
        world.blocks.update(dict.fromkeys((*bp["wall_cells"], *bp["roof_cells"]), "cobblestone"))
        world.blocks.update({(x, 63, 0): "grass_block" for x in range(-19, -3)})
        world.door = bp["door_cells"][0]
        world.blocks.update(dict.fromkeys(bp["door_cells"], "oak_door"))
        world.st.update(pos=[-18.5, 64.0, 0.5], is_day=False, time_of_day=18000)
        ex, state = world.session()
        memo_for(state).set_camp(bp["center"], shelter_tier=1)
        return world, ex, state

    def test_shelter_retries_once_and_closes_the_door_from_inside(self):
        for error in (nav.NoObservedWaypoint, nav.SegmentedRouteLimit):
            with self.subTest(error=error):
                world, ex, state = self._refuge()
                with (patch.object(spawn_shelter, "move_segmented", side_effect=error("blocked")),
                      patch.object(world, "move_to", wraps=world.move_to) as move):
                    drive(make("enter_spawn_shelter"), ex, state)
                outer = [c.kwargs for c in move.call_args_list
                         if tuple(c.kwargs["pos"]) == (-2.5, 64, 0.5)]
                self.assertEqual(len(outer), 1)
                self.assertEqual((outer[0]["rng"], outer[0]["timeout"], outer[0]["stop_on"]),
                                 (0, 8.0, ("hurt", "death")))
                self.assertEqual(world.switches, [((-3, 64, 0), True), ((-1, 64, 0), False)])
                self.assertTrue(state.is_in_sealed_shelter())

    def test_shelter_rechecks_range_height_dry_ground_and_landing_after_segments(self):
        for case in ("far", "steep", "wet", "airborne", "wet landing", "water crossing"):
            with self.subTest(case=case):
                world, ex, state = self._refuge()

                def failed_segments(*args, **kwargs):
                    if case == "far":
                        world.st["pos"][0] -= 1
                    elif case == "steep":
                        world.st["pos"] = [-10.5, 71, 0.5]
                    elif case == "wet":
                        world.st["in_water"] = True
                    elif case == "airborne":
                        world.st["on_ground"] = False
                    elif case == "wet landing":
                        world.blocks[(-3, 63, 0)] = "water"
                    else:
                        world.blocks[(-9, 63, 0)] = "water"
                    raise nav.NoObservedWaypoint("blocked")

                with (patch.object(spawn_shelter, "move_segmented", side_effect=failed_segments) as segmented,
                      self.assertRaises(Replan)):
                    drive(make("enter_spawn_shelter"), ex, state)
                segmented.assert_called_once()
                self.assertEqual(ex.acts, [])
                self.assertFalse(state.is_in_sealed_shelter())

    def test_shelter_does_not_open_door_after_failed_or_unconfirmed_direct_move(self):
        for result in (ApiError("path_not_found", "blocked"), {"pos": [-2.5, 64, 0.5]},
                       {"pos": [-2.5, 64, 0.5], "interrupted_by": "hurt"}):
            with self.subTest(result=result):
                world, ex, state = self._refuge()
                with (patch.object(spawn_shelter, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked")),
                      patch.object(world, "move_to", side_effect=[result]) as move,
                      self.assertRaises(Replan)):
                    drive(make("enter_spawn_shelter"), ex, state)
                move.assert_called_once()
                self.assertEqual(world.switches, [])
                self.assertFalse(state.is_in_sealed_shelter())

    def test_craft_gear_retries_near_table_and_crafts_but_does_not_opt_in_across_water_or_high_drop(self):
        for dy, across_water in ((-4, False), (-4, True), (-7, False)):
            with self.subTest(dy=dy, across_water=across_water):
                y = 64 + dy
                table = (10, y, 0)
                blocks = {(0, 63, 0): "grass_block", table: "crafting_table",
                          (10, y - 1, 0): "stone", (9, y - 1, 0): "stone"}
                if across_water:
                    blocks[(5, 63, 0)] = "water"
                arrived = [9.5, y, 0.5]

                def land_at_table(dest, **_):
                    self.assertEqual(tuple(dest), table)
                    world.st["pos"] = arrived
                    return {"pos": arrived}

                world = NavRecoverySkillWorld(blocks=blocks, items={"cobblestone": 3, "stick": 2},
                                              move_handler=land_at_table)
                ex, state = world.session()
                with (patch("mcagent.loop.starter_skills.move_or_fallback", wraps=move_or_fallback) as approach,
                      patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked"))):
                    skill = make("craft_gear", {"item": "stone_pickaxe"})
                    if dy == -4 and not across_water:
                        drive(skill, ex, state)
                        self.assertEqual(state.count("stone_pickaxe"), 1)
                        self.assertEqual(world.move_count, 1)
                    else:
                        with self.assertRaises(Replan):
                            drive(skill, ex, state)
                        self.assertEqual(world.move_count, 0)
                approach.assert_called_once()
                self.assertIs(approach.call_args.kwargs.get("allow_direct_after_segments", False),
                              dy == -4 and not across_water)

    def test_scout_retries_near_dry_land_without_bypassing_water_height_or_brake(self):
        for dy, across_water, brake in ((-4, False, 0), (-4, True, 0), (-7, False, 0), (-4, False, 8)):
            with self.subTest(dy=dy, across_water=across_water, brake=brake):
                VISITED_ANCHORS.clear()
                land = [10.5, 64 + dy, 0.5]
                blocks = {(0, 63, 0): "grass_block", (10, 63 + dy, 0): "grass_block"}
                if across_water:
                    blocks[(5, 63, 0)] = "water"
                world = NavRecoverySkillWorld(blocks=blocks)
                ex, state = world.session()
                scout = make("scout_island")
                scout.brake_relocation_distance = brake
                with (patch("mcagent.loop.starter_skills.move_or_fallback", wraps=move_or_fallback) as approach,
                      patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked")),
                      patch.object(world, "move_to", wraps=world.move_to) as move):
                    if dy == -4 and not across_water and not brake:
                        drive(scout, ex, state)
                        self.assertEqual(state.pos, land)
                        move.assert_called_once()
                        self.assertEqual(move.call_args.kwargs["pos"], land)
                    else:
                        with self.assertRaises(Replan):
                            drive(scout, ex, state)
                        self.assertNotIn(land, [c.kwargs["pos"] for c in move.call_args_list])
                land_calls = [c for c in approach.call_args_list if c.args[2] == land]
                self.assertEqual(len(land_calls), int(not across_water))
                if land_calls:
                    self.assertIs(land_calls[0].kwargs.get("allow_direct_after_segments", False),
                                  dy == -4 and not brake)

    def test_scout_retries_known_surface_target_outside_ordinary_candidate_list(self):
        land = [2.5, 70, 0.5]
        world = NavRecoverySkillWorld(blocks={(0, 63, 0): "grass_block", (2, 69, 0): "grass_block"})
        ex, state = world.session()
        with (patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked")) as segmented,
              patch.object(world, "move_to", wraps=world.move_to) as move):
            drive(make("scout_island"), ex, state)
        segmented.assert_called_once()
        move.assert_called_once()
        self.assertEqual(move.call_args.kwargs["pos"], land)
        self.assertEqual(state.pos, land)


class CampAndStationNearRetryTests(unittest.TestCase):
    def test_camp_setup_retries_ring_approach_after_protected_placement(self):
        world = CampGridWorld(
            pos=(6.5, 64, 0.5), items={"chest": 1},
            blocks={(x, 63, 0): "grass_block" for x in (6, 7, 14, 15)} | {(0, 67, 0): "stone"},
        )
        ex, state = world.session()
        place = world.place

        def refuse_protected_site(item, pos, **kwargs):
            if tuple(pos) == (7, 64, 0):
                world.st["pos"] = [0.5, 68, 0.5]  # Position changed during the failed place.
                raise ApiError("protected_region", "protected camp site")
            return place(item, pos, **kwargs)

        with (patch.object(world, "place", side_effect=refuse_protected_site),
              patch.object(camp_base, "move_or_fallback", wraps=move_or_fallback) as approach,
              patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked")) as segmented):
            drive(make("manage_camp_chest", {"mode": "setup"}), ex, state)
        segmented.assert_called_once()

        approach.assert_called_once()
        self.assertIs(approach.call_args.kwargs.get("allow_direct_after_segments", False), True)
        self.assertEqual(ex.acts.count("move_to"), 1)
        self.assertEqual(world.blocks[14, 64, 0], "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [14, 64, 0])

    def test_camp_withdraw_opens_box_after_near_retry_but_does_not_try_across_water(self):
        for distance, drop, across_water in ((14, 6, False), (14, 6, True), (14, 7, False), (15, 6, False)):
            with self.subTest(distance=distance, drop=drop, across_water=across_water):
                y = 64 - drop
                stand = (distance, y, 0)
                chest = (distance + 1, y, 0)
                blocks = {(0, 63, 0): "grass_block", (distance, y - 1, 0): "stone", chest: "chest"}
                if across_water:
                    blocks[7, 63, 0] = "water"
                world = CampGridWorld(blocks=blocks, containers={chest: {"bread": 8}})
                ex, state = world.session()
                flow = camp_base._open_specific_chest(ex, state, chest)
                eligible = distance == 14 and drop == 6 and not across_water
                with (patch.object(camp_base, "move_or_fallback", wraps=move_or_fallback) as approach,
                      patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked"))):
                    if eligible:
                        drive(flow, ex)
                    else:
                        with self.assertRaises(EnvBlocked):
                            drive(flow, ex)
                approach.assert_called_once()
                self.assertIs(approach.call_args.kwargs.get("allow_direct_after_segments", False), eligible)
                self.assertEqual(ex.acts, ["move_to", "window/view"] if eligible else [])
                if eligible:
                    self.assertEqual(state.pos, [stand[0] + 0.5, stand[1], stand[2] + 0.5])

    def test_t2_station_and_entity_approaches_retry_only_from_near_dry_ground(self):
        for approach_kind in ("station", "entity"):
            for case in ("dry", "steep", "far", "wet", "submerged", "airborne", "water crossing", "drift"):
                with self.subTest(approach=approach_kind, case=case):
                    x, y = (15 if case == "far" else 14), (57 if case == "steep" else 58)
                    station = (x + 1, y, 0)
                    blocks = {(0, 63, 0): "grass_block", (x, y - 1, 0): "stone"}
                    if approach_kind == "station":
                        blocks[station] = "smithing_table"
                    if case == "water crossing":
                        blocks[7, 63, 0] = "water"
                    world = NavRecoverySkillWorld(blocks=blocks)
                    world.st.update(in_water=case == "wet", submerged=case == "submerged",
                                    on_ground=case != "airborne")
                    ex, state = world.session()

                    def approach(*args, **kwargs):
                        if case == "drift":
                            world.st["pos"][0] -= 1  # Start was in bounds; fresh status is not.
                        return move_or_fallback(*args, **kwargs)

                    def flow():
                        if approach_kind == "station":
                            result.append((yield from t2_workstations._approach_station(
                                ex, state, state.st, "smithing_table", station, dim="overworld", max_distance=24,
                            )))
                        else:
                            result.append((yield from t2_workstations._approach_entity(
                                ex, state, {"id": 1, "pos": [x + 1.5, y, 0.5]},
                            )))

                    result = []
                    with (patch.object(t2_workstations, "move_or_fallback", side_effect=approach) as move,
                          patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("blocked")),
                          patch.object(nav, "escape_water_to_dry_shore", return_value=iter(())),
                          patch("mcagent.skills.reach_check.sleep")):
                        drive(flow(), ex)
                    move.assert_called_once()
                    self.assertIs(move.call_args.kwargs.get("allow_direct_after_segments", False),
                                  case in ("dry", "water crossing", "drift"))
                    self.assertEqual(result, [case == "dry"])
                    self.assertEqual(world.move_count, int(case == "dry"))


class GatherWoodDepthTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def assert_exposed_log_blocked(self, ex, state):
        with patch("mcagent.loop.starter_skills.move_or_fallback",
                   side_effect=AssertionError("must not route to a buried log")):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(make("gather_wood", {"count": 1}), ex, state, max_steps=1)
        self.assertEqual(blocked.exception.missing_predicate, "exposed_log")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])

    def test_surface_scan_with_only_buried_logs_suspends_without_polluting_wood_memo(self):
        buried = {(44, 2, 0): "oak_log", (44, 10, 0): "oak_log"}
        world = NavRecoverySkillWorld(pos=(0.5, 83.0, 0.5), blocks={(0, 82, 0): "grass_block", **buried})
        ex, state = world.session()
        find_blocks = world.find_blocks

        def scan(*, types, radius, limit):
            found = find_blocks(types=types, radius=radius, limit=limit)
            if radius == 64:
                # Reproduce the reported payload even though these positions exceed the fixture's spherical radius.
                return {"blocks": [{"name": name, "pos": list(pos)} for pos, name in buried.items()]}
            return found

        with patch.object(world, "find_blocks", side_effect=scan):
            self.assert_exposed_log_blocked(ex, state)

        memo = memo_for(state)
        self.assertEqual(memo.query("wood", include_unreachable=True), [])
        self.assertIsNone(memo.query_unvisited_radar_direction(state.pos, kinds=("forest",)))

    def test_surface_search_ignores_buried_wood_already_in_memo(self):
        world = NavRecoverySkillWorld(pos=(0.5, 83.0, 0.5), blocks={(0, 82, 0): "grass_block"})
        ex, state = world.session()
        memo = memo_for(state)
        deep_log = (44, 10, 0)
        memo.record_seen("wood", "oak_log", deep_log)

        self.assert_exposed_log_blocked(ex, state)

        self.assertEqual([entry.pos for entry in memo.query("wood")], [deep_log])

    def test_surface_search_does_not_route_to_buried_base_of_visible_log(self):
        world = NavRecoverySkillWorld(pos=(0.5, 72.0, 0.5), blocks={
            (0, 71, 0): "grass_block", (4, 48, 0): "oak_log", (4, 47, 0): "oak_log",
        })
        ex, state = world.session()

        self.assert_exposed_log_blocked(ex, state)

    def test_low_surface_tree_and_log_in_known_mine_remain_gatherable(self):
        def approach(ex, state, pos, **kwargs):
            # Supply an adjacent landing; vertical pathfinding is not under test.
            stand = [pos[0] - 0.5, pos[1], pos[2] + 0.5]
            yield rec("move_to", ex.move_to(pos=stand, rng=0.4), pos=stand)
            return {"ok": True}

        for underground, origin_y, log_y in ((False, 72, 62), (True, 65, 44)):
            with self.subTest(underground=underground):
                reset_world_memo()
                target = (4, log_y, 0)
                blocks = {(0, origin_y - 1, 0): "stone", target: "oak_log",
                          (4, log_y - 1, 0): "stone", (3, log_y - 1, 0): "stone"}
                level_log = (2, origin_y, 0)
                if underground:
                    blocks[level_log] = "oak_log"
                world = NavRecoverySkillWorld(pos=(0.5, origin_y, 0.5), blocks=blocks)
                ex, state = world.session()
                if underground:
                    memo = memo_for(state)
                    memo.set_mine_shaft((-1, origin_y + 1, 0), lowest_y=origin_y,
                                        lowest_pos=(0, origin_y, 0))
                    memo.record_seen("wood", "oak_log", level_log, status="protected")

                with patch("mcagent.loop.starter_skills.move_or_fallback", side_effect=approach):
                    drive(make("gather_wood", {"count": 1}), ex, state)

                self.assertIn(("dig", {"pos": list(target)}), world.calls)
                self.assertEqual(state.count("oak_log"), 1)


class ScoutIslandL2PrimitivesRecoveryTests(unittest.TestCase):
    """ScoutIsland 结合 breach_1x2、step_up_1x2、sneak_bridge 与 not cands 的脱困。"""

    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        VISITED_ANCHORS.clear()
        KNOWN_TABLES.clear()
        PROTECTED_ZONES.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()
        VISITED_ANCHORS.clear()

    def test_scout_island_escaping_stalled_via_unmocked_breach_1x2(self):
        """ScoutIsland 遇 stalled 后通过真实 nav.recover_move (breach_1x2) 挖开泥土墙脱困。"""
        blocks = {
            (0, 63, 0): "grass_block",  # 站立脚下
            (1, 63, 0): "grass_block",  # 待破拆列的底面承重
            (1, 64, 0): "dirt",         # 挡路下半格
            (1, 65, 0): "dirt",         # 挡路上半格
            (-1, 64, 0): "obsidian",    # 其余三面用黑曜石墙围住（不可破拆，无相邻平地）
            (-1, 65, 0): "obsidian",
            (0, 64, 1): "obsidian",
            (0, 65, 1): "obsidian",
            (0, 64, -1): "obsidian",
            (0, 65, -1): "obsidian",
            (10, 63, 0): "grass_block", # 远端探索候选
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"wooden_pickaxe": 1},
            move_failures={(10.5, 64.0, 0.5): "stalled"},
        )
        ex, state = world.session()

        steps = drive(make("scout_island", {"radius": 32}), ex, state)
        ops = [s["op"] for s in steps]
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertIn("dig", ops)
        self.assertNotIn((1, 64, 0), world.blocks)
        self.assertNotIn((1, 65, 0), world.blocks)
        self.assertIn((-1, 64, 0), world.blocks)
        self.assertEqual(VISITED_ANCHORS, [(1.5, 0.5)])

    def test_direct_breach_leaves_both_cells_intact_when_one_is_leased(self):
        furnace, head = (1, 64, 0), (1, 65, 0)
        world = NavRecoverySkillWorld(blocks={furnace: "furnace", head: "dirt"})
        ex, state = world.session()
        lease_book_for(state).register_lease(furnace, input_item="raw_iron", count=5)
        with self.assertRaises(Replan):
            drive(nav.breach_1x2(ex, state, [head, furnace]), ex)
        self.assertEqual(world.blocks, {furnace: "furnace", head: "dirt"})

    def test_scout_island_escaping_stalled_via_unmocked_step_up_1x2(self):
        """ScoutIsland 遇 stalled 后通过真实 nav.recover_move (step_up_1x2) 垫高翻越 2 格黑曜石高台。"""
        blocks = {
            (0, 63, 0): "grass_block",   # 站立地面
            (1, 63, 0): "grass_block",   # 高台底座
            (1, 64, 0): "obsidian",      # 2格高台下半
            (1, 65, 0): "obsidian",      # 2格高台上半（台面 y=66）
            (-1, 63, 0): "grass_block",  # 侧向垫脚立柱底板
            (0, 64, 1): "obsidian",      # 侧面围墙
            (0, 65, 1): "obsidian",
            (0, 64, -1): "obsidian",
            (0, 65, -1): "obsidian",
            (10, 63, 0): "grass_block",  # 远端探索候选
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"cobblestone": 5},
            move_failures={
                (10.5, 64.0, 0.5): "stalled",
                (-0.5, 64.0, 0.5): "stalled",  # 阻止地面侧向步进，迫使进入 Step 5 step_up_1x2
            },
        )
        ex, state = world.session()

        steps = drive(make("scout_island", {"radius": 32}), ex, state)
        ops = [s["op"] for s in steps]
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertIn("place", ops)
        self.assertEqual(world.st["pos"], [1.5, 66.0, 0.5])
        self.assertEqual(VISITED_ANCHORS, [(1.5, 0.5)])

    def test_scout_island_escaping_stalled_via_unmocked_sneak_bridge(self):
        """ScoutIsland 遇 stalled 后通过真实 nav.recover_move (sneak_bridge) 潜行铺桥跨越 1 格空隙。"""
        blocks = {
            (0, 63, 0): "grass_block",   # 站立地面
            # (1, 63, 0) 为空气（1格空隙）
            (2, 63, 0): "grass_block",   # 对岸安全立足陆地（距自身 1.5 < 5.0，不会被选为 scout 候选）
            (-1, 64, 0): "obsidian",     # 其余三面黑曜石围住
            (-1, 65, 0): "obsidian",
            (0, 64, 1): "obsidian",
            (0, 65, 1): "obsidian",
            (0, 64, -1): "obsidian",
            (0, 65, -1): "obsidian",
            (10, 63, 0): "grass_block",  # 远端探索候选
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"cobblestone": 5},
            move_failures={(10.5, 64.0, 0.5): "stalled"},
        )
        ex, state = world.session()

        steps = drive(make("scout_island", {"radius": 32}), ex, state)
        ops = [s["op"] for s in steps]
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertEqual(world.blocks.get((1, 63, 0)), "cobblestone")
        self.assertFalse(world.st["sneaking"])
        self.assertEqual(VISITED_ANCHORS, [(2.5, 0.5)])

    def test_scout_island_stalled_recovery_bounded_to_once_per_run(self):
        """ScoutIsland 首次 stalled 触发脱困但位移不足 0.8m，第二次候选仍 stalled 时不再重复调用脱困，以 Replan 结束。"""
        blocks = {
            (10, 63, 0): "grass_block",
            (14, 63, 0): "grass_block",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            move_failures={
                (10.5, 64.0, 0.5): "stalled",
                (14.5, 64.0, 0.5): "stalled",
            },
        )
        ex, state = world.session()

        recovery_calls = 0

        def dummy_recover_stuck(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            nonlocal recovery_calls
            recovery_calls += 1
            pos = [0.6, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=dummy_recover_stuck, create=True):
            with self.assertRaises(Replan):
                drive(make("scout_island", {"radius": 32}), ex, state)

        self.assertEqual(recovery_calls, 1)
        self.assertEqual(VISITED_ANCHORS, [])

    def test_scout_island_escaping_stalled_via_breach_1x2(self):
        """ScoutIsland 遇 stalled 后通过 mock-wrapped breach_1x2 破壁脱困，验证一步一动作与锚点登记。"""
        blocks = {
            (0, 63, 0): "grass_block",
            (1, 64, 0): "dirt",
            (1, 65, 0): "dirt",
            (10, 63, 0): "grass_block",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"wooden_pickaxe": 1},
            move_failures={(10.5, 64.0, 0.5): "stalled"},
        )
        ex, state = world.session()

        def recover_with_breach(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            self.assertIsNotNone(protected_fn)
            yield from nav.breach_1x2(ex_in, state_in, [(1, 65, 0), (1, 64, 0)])
            pos = [1.5, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=recover_with_breach, create=True):
            steps = drive(make("scout_island", {"radius": 32}), ex, state)

        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertNotIn((1, 64, 0), world.blocks)
        self.assertNotIn((1, 65, 0), world.blocks)
        self.assertEqual(VISITED_ANCHORS, [(1.5, 0.5)])

    def test_scout_island_escaping_stalled_via_step_up_1x2(self):
        """ScoutIsland 遇 stalled 后通过真实的 nav.step_up_1x2 垫高脱困，验证一步一动作与 protected_fn。"""
        blocks = {
            (0, 63, 0): "grass_block",
            (10, 63, 0): "grass_block",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"dirt": 5},
            move_failures={(10.5, 64.0, 0.5): "stalled"},
        )
        ex, state = world.session()

        def recover_with_step_up(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            self.assertIsNotNone(protected_fn)
            yield from nav.step_up_1x2(ex_in, state_in, [[1, 64, 0], [0, 65, 0]])

        with patch.object(nav, "recover_move", side_effect=recover_with_step_up, create=True):
            steps = drive(make("scout_island", {"radius": 32}), ex, state)

        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["error_code"], "stalled")
        ops = [s["op"] for s in steps]
        self.assertIn("place", ops)
        self.assertEqual(VISITED_ANCHORS, [(1.5, 0.5)])

    def test_scout_island_escaping_stalled_via_sneak_bridge(self):
        """ScoutIsland 遇 stalled 后通过 mock-wrapped nav.sneak_bridge 铺桥脱困，确认松开潜行。"""
        blocks = {
            (0, 63, 0): "grass_block",
            (10, 63, 0): "grass_block",
        }
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"cobblestone": 5},
            move_failures={(10.5, 64.0, 0.5): "stalled"},
        )
        ex, state = world.session()

        def recover_with_bridge(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            self.assertIsNotNone(protected_fn)
            yield from nav.sneak_bridge(ex_in, state_in, [[1, 63, 0], [2, 63, 0]])
            pos = [2.5, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=recover_with_bridge, create=True):
            steps = drive(make("scout_island", {"radius": 32}), ex, state)

        self.assertFalse(world.st["sneaking"])
        self.assertEqual(VISITED_ANCHORS, [(2.5, 0.5)])

    def test_scout_island_not_cands_recover_move_success(self):
        """当周边未搜索到安全陆地方块 (not cands) 时，自动调用一次 nav.recover_move，位移 >=0.8m 则成功返回。"""
        world = NavRecoverySkillWorld(pos=(0.5, 64.0, 0.5), blocks={})
        ex, state = world.session()

        def recover_from_empty(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            pos = [2.0, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=recover_from_empty, create=True):
            drive(make("scout_island", {"radius": 32}), ex, state)

        self.assertEqual(VISITED_ANCHORS, [(2.0, 0.5)])

    def test_scout_island_not_cands_recover_move_insufficient_displacement(self):
        """当 not cands 且脱困位移不足 0.8m 时，抛出 Replan 避免空转。"""
        world = NavRecoverySkillWorld(pos=(0.5, 64.0, 0.5), blocks={})
        ex, state = world.session()

        def recover_fail(ex_in, state_in, dest=None, *, protected_fn=None, min_displacement=0.8, stalled=False):
            pos = [0.6, 64.0, 0.5]
            yield rec("move_to_recover", ex_in.move_to(pos=pos, rng=0.5), pos=pos)

        with patch.object(nav, "recover_move", side_effect=recover_fail, create=True):
            with self.assertRaisesRegex(Replan, "周边未找到可安全落脚的新陆地方块"):
                drive(make("scout_island", {"radius": 32}), ex, state)

        self.assertEqual(VISITED_ANCHORS, [])


class ScoutCanopyDescentTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(_COOLDOWN.clear)

    def test_wood_stalls_handoff_to_scout_until_confirmed_descent(self):
        first, neighbor, second = (5, 111, 0), (6, 111, 0), (-6, 111, 0)
        same_crown = (1.5, 116, 0.5)
        lower, other_approach = (3.5, 113, 0.5), (-3.5, 113, 0.5)
        world = NavRecoverySkillWorld(
            pos=(0.5, 115, 0.5),
            blocks={
                (0, 114, 0): "oak_leaves", (1, 115, 0): "oak_leaves",
                (2, 114, 0): "oak_leaves", (3, 112, 0): "grass_block",
                (-4, 112, 0): "grass_block",
                (5, 110, 0): "dirt", (6, 110, 0): "dirt", (-6, 110, 0): "dirt",
                first: "oak_log", neighbor: "oak_log", second: "birch_log",
            },
            move_failures={lower: ["stalled"], other_approach: "stalled"},
        )
        world.st.update(dimension="overworld", is_day=True)
        ex, state = world.session()
        wood, scout = make("gather_wood", {"count": 1}), make("scout_island")
        prep_wood = replace(GOAL_MAP["prep_wood"], skill_args=(("count", 1),))
        planner = RulePlanner(ledger=(prep_wood,), registry={s.name: type(s) for s in (wood, scout)})

        def recover(ex, state, **kwargs):
            yield rec("move_to_recover", ex.move_to(pos=same_crown), pos=same_crown)

        with patch.object(nav, "recover_move", side_effect=recover):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(wood, ex, state)
        self.assertEqual(
            [tuple(args["pos"]) for op, args in world.calls if op == "move_to"],
            [lower, same_crown, other_approach],
        )
        planner.record_environment_block(wood, blocked.exception, state)

        # An inventory change and an airborne position below the crown are not landings.
        state.set_status({**state.st, "pos": list(lower), "on_ground": False})
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(wood.goal))
        state.set_status({**state.st, "pos": list(same_crown), "on_ground": True})
        state.set_inventory({"items": [{"name": "dirt", "count": 1}]})
        choice = planner.choose(state)
        self.assertEqual(choice.skill.name, scout.name)
        self.assertTrue(choice.environment_recovery)

        # A step back to Y115 is still the original crown; continue to supported Y113.
        world.calls.clear()
        drive(choice.skill, ex, state)
        self.assertEqual(
            [tuple(args["pos"]) for op, args in world.calls if op == "move_to"],
            [(2.5, 115, 0.5), lower],
        )
        self.assertEqual(state.pos, list(lower))
        world.calls.clear()
        wood = planner.choose(state).skill
        self.assertEqual(wood.name, "gather_wood")
        drive(wood, ex, state)
        self.assertNotIn(first, world.blocks)
        self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_wood_skips_same_crown_cluster_on_a_new_run(self):
        log, neighbor = (5, 110, 0), (6, 110, 0)
        approach, same_crown = (3.5, 113, 0.5), (1.5, 116, 0.5)
        world = NavRecoverySkillWorld(
            pos=(0.5, 115, 0.5),
            blocks={
                (0, 114, 0): "oak_leaves", (1, 115, 0): "oak_leaves", (3, 112, 0): "grass_block",
                (5, 109, 0): "dirt", (6, 109, 0): "dirt",
                log: "oak_log", neighbor: "oak_log",
            },
            move_failures={approach: "stalled"},
        )
        ex, state = world.session()

        def recover(ex, state, **kwargs):
            yield rec("move_to_recover", ex.move_to(pos=same_crown))

        with patch.object(nav, "recover_move", side_effect=recover):
            with self.assertRaises(Replan):
                drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"], [approach, same_crown])
        world.calls.clear()
        with self.assertRaisesRegex(EnvBlocked, "原木候选仍在寻路冷却"):
            drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_wood_digs_directly_when_same_crown_recovery_opens_sightline(self):
        log = (1, 111, 0)
        landing = (2.2, 114, 0.5)
        world = NavRecoverySkillWorld(
            pos=(0.5, 115, 0.5),
            blocks={
                (0, 114, 0): "oak_leaves", (2, 113, 0): "oak_leaves",
                log: "oak_log", (1, 110, 0): "dirt",
            },
            move_failures={log: "stalled"},
        )
        ex, state = world.session()

        # The reach wrapper skips a direct route at this height difference.
        # Inject its already-recorded stall to isolate the caller's post-recovery reach check.
        def stalled_approach(ex, state, target, **kwargs):
            try:
                ex.move_to(pos=target)
            except Replan as err:
                yield rec("move_to", pos=target, error_code="stalled")
                return {"ok": False, "error": err}
            self.fail("expected the injected move to stall")

        def recover(ex, state, **kwargs):
            yield rec("move_to_recover", ex.move_to(pos=landing))

        with (patch("mcagent.loop.starter_skills.move_or_fallback", side_effect=stalled_approach),
              patch.object(nav, "recover_move", side_effect=recover)):
            drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"], [log, landing])

    def test_scout_height_window_uses_standing_height(self):
        world = NavRecoverySkillWorld(
            pos=(0.7, 115, 0.1),
            blocks={
                (0, 114, 0): "oak_leaves",
                (7, 111, 0): "blackstone",
                (14, 108, 0): "blackstone",
                (22, 105, 1): "blackstone",
                (22, 104, 0): "grass_block",  # standing height is exactly 10 below the start
                (24, 103, 0): "grass_block",  # 11 below: outside the scout window
            },
        )
        ex, state = world.session()
        steps = drive(make("scout_island", {"radius": 36}), ex, state)
        self.assertEqual([s["route_target"] for s in steps], [[22.5, 105.0, 0.5]] * 3)
        self.assertEqual([s["pos"] for s in steps], [
            [7.5, 112.0, 0.5], [14.5, 109.0, 0.5], [22.5, 106.0, 1.5],
        ])
        self.assertEqual(state.pos, [22.5, 106.0, 1.5])  # dry landing within range=2

    def test_ground_without_a_safe_route_falls_back_to_observed_canopy_descent(self):
        descent = (2.5, 114.0, 0.5)
        world = NavRecoverySkillWorld(
            pos=(0.7, 115, 0.1),
            blocks={
                (0, 114, 0): "oak_leaves",
                (1, 114, 0): "oak_leaves",
                (2, 113, 0): "oak_leaves",
                (0, 112, 1): "lava",
                (6, 104, 0): "grass_block",
            },
            move_failures={(1.5, 115.0, 0.5): "stalled"},
        )
        ex, state = world.session()
        drive(make("scout_island", {"radius": 36}), ex, state)
        self.assertEqual(state.pos, list(descent))
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"], [descent])

    def test_no_safe_descent_blocks_redispatch_until_stance_changes(self):
        world = NavRecoverySkillWorld(
            pos=(0.7, 115, 0.1),
            blocks={
                (0, 114, 0): "oak_leaves", (1, 114, 0): "oak_leaves",
                (2, 109, 0): "oak_leaves",  # verified floor, but a five-block drop
                (0, 113, 1): "lava",
            },
            move_failures={"*": "stalled"},
        )
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={"scout_island": type(make("scout_island"))})
        scout = planner.choose(state).skill
        with self.assertRaises(EnvBlocked) as err:
            drive(scout, ex, state)
        self.assertEqual([args["pos"] for op, args in world.calls if op == "move_to"],
                         [[1.5, 115.0, 0.5]])  # existing supported lateral fallback only
        planner.record_environment_block(scout, err.exception, state)
        self.assertIsNone(planner.choose(state).skill)
        state.set_status({**state.st, "pos": [1.5, 115, 0.5]})
        self.assertEqual(planner.choose(state).skill.name, "scout_island")


class ScoutMineStallTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(_COOLDOWN.clear)

    def _mine(self, *, distant_land=True):
        blocks = {
            (0, 42, 0): "stone",
            (-1, 43, 0): "stone",
            (-2, 44, 0): "stone",
            (0, 43, -1): "stone",
            (0, 44, -2): "stone",
        }
        if distant_land:
            blocks[(-6, 50, 0)] = "stone"
        return NavRecoverySkillWorld(pos=(0.3, 43, 0.3), blocks=blocks, move_failures={"*": "stalled"})

    def _high_mine(self):
        # Keep the ep-000140 stair geometry, but use a built roof so the new
        # natural-mine return path doesn't preempt the scout fallback under test.
        blocks = {
            (0, 64, 0): "stone", (0, 68, 0): "cobblestone",
            (-1, 65, 0): "stone", (-2, 66, 0): "stone",
            (8, 66, 7): "stone", (6, 63, 7): "stone", (1, 61, 8): "stone",
        }
        for x, z in ((1, 0), (0, -1), (0, 1)):
            blocks.update({(x, y, z): "stone" for y in range(64, 69)})
        return NavRecoverySkillWorld(pos=(0.3, 65, 0.4), blocks=blocks, move_failures={
            (8.5, 67, 7.5): "path_not_found",
            (6.5, 64, 7.5): "path_not_found",
            (1.5, 62, 8.5): "path_not_found",
            (-0.5, 66, 0.5): "stalled",
        })

    def test_stalled_high_mine_step_can_climb_without_a_pickaxe(self):
        world = self._high_mine()
        status = world.status
        airborne_sample = False

        def stall_mid_hop(dest, **_):
            nonlocal airborne_sample
            if dest == [-0.5, 66, 0.5]:
                airborne_sample = True

        def status_after_stop(**kwargs):
            nonlocal airborne_sample
            st = status(**kwargs)
            if airborne_sample:
                airborne_sample = False
                return {**st, "on_ground": False}
            return st

        def jump(*, forward, jump, yaw, ms, stop_on):
            self.assertTrue(forward and jump)
            self.assertAlmostEqual(yaw, math.pi / 2)
            self.assertEqual(stop_on, ("hurt", "death"))
            world.st["pos"] = [-0.5, 66.0, 0.4]
            return {"pos": list(world.st["pos"])}

        world.move_handler = stall_mid_hop
        world.status = status_after_stop
        world.control = jump
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([s["error_code"] for s in steps[:4]], ["path_not_found"] * 3 + ["stalled"])
        self.assertEqual(state.pos, [-1.5, 67.0, 0.5])
        self.assertEqual(ex.acts, ["move_to"] * 4 + ["control", "move_to"])

    def test_high_mine_stays_blocked_after_stair_jump_falls_back(self):
        world = self._high_mine()
        # A positive control receipt is not a settled landing.
        world.control = lambda **_: {"pos": [-0.5, 66.0, 0.4], "moved": 1}
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={"scout_island": type(make("scout_island"))})
        scout = planner.choose(state).skill
        with self.assertRaises(EnvBlocked) as caught:
            drive(scout, ex, state)
        self.assertEqual(caught.exception.missing_predicate, "safe_scout_route")
        self.assertEqual(ex.acts.count("control"), 1)
        self.assertEqual(state.pos, [0.3, 65, 0.4])
        planner.record_environment_block(scout, caught.exception, state)
        self.assertIsNone(planner.choose(state).skill)
        self.assertIsNone(planner.make_relocate_skill(state))
        state.set_status({**state.st, "pos": [-0.5, 66.0, 0.4]})
        self.assertEqual(planner.choose(state).skill.name, "scout_island")

    def test_stalled_step_can_climb_with_control(self):
        world = self._mine()
        status = world.status
        airborne_sample = False

        def stall_west(dest, *, rng, move_count):
            nonlocal airborne_sample
            if dest == [-0.5, 44.0, 0.5] and rng == 0.4:
                airborne_sample = True
            return None

        def status_after_stop(**kwargs):
            nonlocal airborne_sample
            st = status(**kwargs)
            if airborne_sample:
                airborne_sample = False
                return {**st, "on_ground": False}  # the watchdog released /move_to mid-hop
            return st

        world.move_handler = stall_west
        world.status = status_after_stop

        def jump(*, forward, jump, yaw, ms, stop_on):
            self.assertTrue(forward and jump)
            self.assertAlmostEqual(yaw, math.pi / 2)
            self.assertLessEqual(ms, 400)
            self.assertEqual(stop_on, ("hurt", "death"))
            world.st["pos"] = [-0.5, 44.0, 0.3]
            return {"pos": list(world.st["pos"])}

        world.control = jump
        ex, state = world.session()
        drive(make("scout_island", {"radius": 36}), ex, state, max_steps=20)
        self.assertEqual(state.pos, [-0.5, 44.0, 0.3])

    def test_unsafe_control_lane_leaves_next_stair_available(self):
        for obstacle, name in (((-2, 44, 0), "air"), ((-1, 44, -1), "lava")):
            with self.subTest(obstacle=obstacle):
                reset_world_memo()
                world = self._mine()
                world.blocks[obstacle] = name
                north = (0.5, 44.0, -0.5)
                world.move_failures[north] = lambda _: ""
                world.control = lambda **_: self.fail("不应向无挡墙或侧邻岩浆的台阶发按键")
                ex, state = world.session()
                drive(make("scout_island", {"radius": 36}), ex, state, max_steps=20)
                self.assertEqual(state.pos, list(north))

    def test_scout_staircase_uses_alternate_route_around_active_furnace(self):
        furnace = (-1, 45, 0)  # head clearance for the preferred west stair
        west, north = (-0.5, 44.0, 0.5), (0.5, 44.0, -0.5)
        for dimension, expected in (("overworld", north), ("the_nether", west)):
            with self.subTest(dimension=dimension):
                reset_world_memo()
                world = self._mine(distant_land=False)
                world.blocks[furnace] = "furnace"
                world.items["stone_pickaxe"] = 1
                world.move_failures.update({west: lambda _: "", north: lambda _: ""})
                ex, state = world.session()
                lease_book_for(state).register_lease(
                    furnace, input_item="raw_iron", count=5, dimension=dimension,
                )
                drive(make("scout_island", {"radius": 36}), ex, state, max_steps=20)
                self.assertEqual(state.pos, list(expected))
                self.assertEqual(world.blocks.get(furnace), "furnace" if dimension == "overworld" else None)

    def test_falling_back_after_ascent_tries_the_other_stair(self):
        world = self._mine(distant_land=False)
        west, north = (-0.5, 44.0, 0.5), (0.5, 44.0, -0.5)

        def fall_at_next_step(dest):
            world.st["pos"] = [0.3, 43, 0.3]
            return "stalled"

        world.move_failures.update({
            west: lambda _: "",
            north: lambda _: "",
            (-1.5, 45.0, 0.5): fall_at_next_step,
        })
        ex, state = world.session()
        drive(make("scout_island", {"radius": 36}), ex, state, max_steps=20)
        self.assertEqual(state.pos, list(north))

    def test_unmoved_scout_is_not_redispatched_until_observation_changes(self):
        for distant_land in (True, False):
            with self.subTest(distant_land=distant_land):
                reset_world_memo()
                world = self._mine(distant_land=distant_land)
                jumps = []

                def immobile_jump(**keys):
                    jumps.append(keys["yaw"])
                    # A positive receipt is not evidence that the bot reached the next step.
                    return {"moved": 1, "pos": [-0.5, 44.0, 0.3]}

                world.control = immobile_jump
                ex, state = world.session()
                planner = RulePlanner(ledger=(), registry={"scout_island": type(make("scout_island"))})
                scout = planner.choose(state).skill
                with self.assertRaises(EnvBlocked) as ctx:
                    drive(scout, ex, state, max_steps=20)
                self.assertEqual(state.pos, [0.3, 43, 0.3])
                self.assertEqual(jumps, [math.pi / 2, 0])
                planner.record_environment_block(scout, ctx.exception, state)
                self.assertIsNone(planner.choose(state).skill)
                state.set_status({**state.st, "pos": [0.3, 44.0, -0.5]})
                self.assertIsNone(planner.choose(state).skill)
                state.set_status({**state.st, "pos": [8.3, 44.0, 0.3]})
                self.assertEqual(planner.choose(state).skill.name, "scout_island")


class CraftGearAndMineStoneStalledHandlingTests(unittest.TestCase):
    """验证 CraftGear 与 MineStone 对 stalled 错误的处理契约。"""

    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        KNOWN_TABLES.clear()
        PROTECTED_ZONES.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()
        KNOWN_TABLES.clear()

    def test_craft_gear_handles_stalled_on_table_and_places_new_table(self):
        """CraftGear 前往已有工作台遭遇 stalled 时，遗忘该台并在原地合成放置新工作台完成合成。"""
        world = NavRecoverySkillWorld(
            items={"oak_planks": 4, "stick": 2, "cobblestone": 3},
            blocks={(10, 64, 0): "crafting_table", (0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
            move_failures={(10.0, 64.0, 0.0): "stalled"},
        )
        ex, state = world.session()
        KNOWN_TABLES.append((10, 64, 0))
        # 保留矿道入口，旧工作台寻路失败后才使用该列的备用放台位。
        memo_for(state).set_camp(state.pos, mine_entry=(1, 64, 0))

        steps = drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "craft", "place", "craft"])
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertNotIn((10, 64, 0), KNOWN_TABLES)
        self.assertEqual(world.blocks[tuple(steps[2]["result"]["pos"])], "crafting_table")
        self.assertTrue(memo_for(state).is_blocked((10, 64, 0), category="station"))

    def test_mine_stone_handles_stalled_on_stone_and_mines_alternative(self):
        """MineStone 前往石头遭遇 stalled 时，记录不可达格并切换至备用石头完成挖掘。"""
        world = NavRecoverySkillWorld(
            pos=(0.5, 64.0, 0.5),
            items={"wooden_pickaxe": 1},
            blocks={
                (5, 64, 0): "stone",  # 优先 (dist 5.12)，但卡顿不可达
                (0, 64, 7): "stone",  # 备选 (dist 6.6)，移动至近旁挖掘
            },
            move_failures={(5.0, 64.0, 0.0): "stalled"},
            move_handler=lambda dest, rng=1, move_count=1: (
                (world.calls.append(("move_to", {"pos": [0.5, 64.0, 5.5]})),
                 world.st.__setitem__("pos", [0.5, 64.0, 5.5]),
                 {"pos": [0.5, 64.0, 5.5]})[2]
                if dest == [0.0, 64.0, 7.0] else None
            ),
        )
        world.st["held"] = {"name": "wooden_pickaxe"}
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 1}), ex, state)
        ops = [s["op"] for s in steps]
        self.assertEqual(ops, ["move_to", "move_to", "dig"])
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertEqual(steps[0]["pos"], [5, 64, 0])
        self.assertEqual(steps[1]["pos"], [0, 64, 7])
        self.assertEqual(steps[2]["pos"], [0, 64, 7])
        self.assertGreaterEqual(state.count("cobblestone"), 1)


_STARTER_STONE_FACE = {(62, y, z): "stone" for y in range(64, 67) for z in range(9, 13)}


class _StarterFieldWorld(NavRecoverySkillWorld):
    """记录实际手持、合成站位，并在批尾收取石块掉落。"""

    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, *, items, blocks=None, empty_pick_receipt=False):
        floor = {(x, 63, z): "grass_block" for x in range(62, 66) for z in range(9, 13)}
        super().__init__(pos=(64.5, 64, 10.5), blocks={**floor, **(blocks or {})}, items=items)
        held = {"name": "wooden_pickaxe", "durability": [59, 59]} if items.get("wooden_pickaxe") else None
        self.st.update(dimension="overworld", is_day=True, held=held)
        self.pending_cobble = 0
        self.empty_pick_receipt = empty_pick_receipt
        self.tool_crafts = []

    def session(self):
        ex, state = super().session()
        memo_for(state).set_spawn([0, 64, 0])
        return ex, state

    def inventory(self, timeout=10):
        return {**super().inventory(timeout), "held": self.st["held"]}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if slot == "hand":
            self.st["held"] = {"name": item}
        return result

    def place(self, item, pos=None, *, stop_on=None):
        result = super().place(item, pos, stop_on=stop_on)
        self.st["held"] = {"name": item} if self.items[item] else None
        return result

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "stone":
            if collect:
                self.items["cobblestone"] += self.pending_cobble
                result["gained"] = {"cobblestone": 1 + self.pending_cobble}
                self.pending_cobble = 0
            else:
                self.pending_cobble += 1
                result["gained"] = {}
        return {**result, "tool": (self.st["held"] or {}).get("name")}

    def craft(self, item, count=1, *, stop_on=None):
        if item not in ("stone_pickaxe", "stone_axe"):
            return super().craft(item, count, stop_on=stop_on)
        table = next((cell for cell, block in self.blocks.items() if block == "crafting_table"), None)
        if table is None:
            raise ApiError("need_crafting_table", "need nearby crafting_table")
        self.tool_crafts.append((item, table, tuple(self.st["pos"])))
        if item == "stone_pickaxe" and self.empty_pick_receipt:
            self.calls.append(("craft", {"item": item, "count": count}))
            self.empty_pick_receipt = False
            return {"crafted": item, "gained": 0, "used_table": True}
        return super().craft(item, count, stop_on=stop_on)


class StarterFieldToolUpgradeTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(_COOLDOWN.clear)

    def test_mine_stone_upgrades_after_three_wooden_digs_and_retries_empty_craft_here(self):
        # 满耐久木镐和连通石面本可一批挖 4 块；必须提前收取前 3 块来升镐。
        world = _StarterFieldWorld(
            blocks=_STARTER_STONE_FACE,
            items={"wooden_pickaxe": 1, "crafting_table": 1, "stick": 2},
            empty_pick_receipt=True,
        )
        ex, state = world.session()
        origin = tuple(state.pos)

        with patch("mcagent.loop.starter_skills.time.sleep"):
            steps = drive(make("mine_stone", {"count": 8}), ex, state)

        work = [
            (s["op"], s["result"]["dug"] if s["op"] == "dig" else s["item"])
            for s in steps if s["op"] in ("dig", "place", "craft")
        ]
        self.assertEqual(
            work,
            [("dig", "stone")] * 3
            + [("place", "crafting_table"), ("craft", "stone_pickaxe"), ("craft", "stone_pickaxe")]
            + [("dig", "crafting_table")] + [("dig", "stone")] * 5,
        )
        stone_digs = [s for s in steps if s["op"] == "dig" and s["result"]["dug"] == "stone"]
        self.assertEqual(
            [s["result"]["tool"] for s in stone_digs], ["wooden_pickaxe"] * 3 + ["stone_pickaxe"] * 5,
        )
        self.assertEqual([s["result"]["gained"] for s in steps if s["op"] == "craft"], [0, 1])
        self.assertIn("stone_pickaxe", [s["item"] for s in steps if s["op"] == "equip"])
        self.assertNotIn("move_to", ex.acts)
        placed = next(s for s in steps if s["op"] == "place")
        reclaimed = next(s for s in steps if s["op"] == "dig" and s["result"]["dug"] == "crafting_table")
        table = tuple(placed["result"]["pos"])
        self.assertEqual(world.tool_crafts, [("stone_pickaxe", table, origin)] * 2)
        self.assertEqual(tuple(reclaimed["pos"]), table)
        self.assertNotIn(table, world.blocks)
        self.assertNotIn(table, memo_for(state).stations("crafting_table"))
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_axe"), 0)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("stick"), 0)
        self.assertEqual(state.count("cobblestone"), 5)

    def test_mine_stone_counts_three_collected_even_when_inventory_returns_to_start(self):
        table = (65, 64, 10)
        world = _StarterFieldWorld(
            blocks={**_STARTER_STONE_FACE, table: "crafting_table"},
            items={"wooden_pickaxe": 1, "stick": 2, "cobblestone": 3},
        )
        ex, state = world.session()
        before = {"cobblestone": state.count("cobblestone")}
        skill = make("mine_stone", {"count": 3})

        steps = drive(skill, ex, state)

        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"], ["stone_pickaxe"])
        self.assertEqual(
            [(s["result"]["dug"], s["result"]["tool"]) for s in steps if s["op"] == "dig"],
            [("stone", "stone_pickaxe")] * 3,
        )
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertNotIn("place", ex.acts)
        self.assertEqual(state.count("cobblestone"), before["cobblestone"])
        self.assertEqual(skill.verify_done(state, before), "")

    def test_craft_stone_axe_reclaims_placed_table_using_the_axe(self):
        world = _StarterFieldWorld(items={"crafting_table": 1, "stick": 2, "cobblestone": 3})
        ex, state = world.session()

        steps = drive(make("craft_gear", {"item": "stone_axe"}), ex, state)

        self.assertEqual([s["op"] for s in steps], ["place", "craft", "equip", "dig"])
        placed, crafted, equipped, reclaimed = steps
        self.assertEqual(placed["item"], "crafting_table")
        self.assertEqual(crafted["item"], "stone_axe")
        self.assertEqual(equipped["item"], "stone_axe")
        self.assertEqual(reclaimed["pos"], placed["result"]["pos"])
        self.assertEqual((reclaimed["result"]["dug"], reclaimed["result"]["tool"]), ("crafting_table", "stone_axe"))
        table = tuple(reclaimed["pos"])
        self.assertNotIn(table, world.blocks)
        self.assertNotIn(table, memo_for(state).stations("crafting_table"))
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("stone_axe"), 1)

    def test_gather_wood_crafts_stone_axe_and_uses_it_on_first_log(self):
        log = (62, 64, 10)
        world = _StarterFieldWorld(
            blocks={log: "oak_log"}, items={"crafting_table": 1, "oak_log": 1, "cobblestone": 3},
        )
        ex, state = world.session()

        skill = make("gather_wood", {"count": 1})
        steps = drive(skill, ex, state)

        work = [
            (s["op"], s["result"]["tool"] if s["op"] == "dig" else s["item"])
            for s in steps if s["op"] == "craft" or (s["op"] == "dig" and tuple(s["pos"]) == log)
        ]
        self.assertEqual(work, [
            ("craft", "oak_planks"), ("craft", "stick"), ("craft", "stone_axe"), ("dig", "stone_axe"),
        ])
        self.assertNotIn(log, world.blocks)
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(state.count("stone_axe"), 1)
        self.assertEqual(skill.verify_done(state, {"oak_log": 1}), "")

    def test_gather_wood_skips_axe_preparation_when_timed_out_craft_has_spent_materials(self):
        for night in (False, True):
            with self.subTest(night=night):
                log, table = (62, 64, 10), (65, 64, 10)
                world = _StarterFieldWorld(
                    blocks={log: "oak_log", table: "crafting_table"},
                    items={"crafting_table": 1, "oak_log": 1, "stick": 2, "cobblestone": 3},
                )
                world.st.update(on_ground=True, is_day=not night, time_of_day=15000 if night else 6000)
                ex, state = world.session()

                def spend_stick_and_timeout(*args, **kwargs):
                    world.items["stick"] -= 1
                    raise ApiError("window_timeout", "windowOpen")

                with patch.object(world, "craft", side_effect=spend_stick_and_timeout) as craft:
                    with patch("mcagent.skills.recipes.time.sleep"):
                        with self.assertRaisesRegex(Replan, "材料减少"):
                            drive(craft_recipe(ex, state, "stone_pickaxe", table_pos=table), ex)
                    del world.blocks[table]
                    world.items["stick"] = 0  # 无棍、有原木和随身台；正常应先备料再放台。
                    state.invalidate_inventory()
                    world.calls.clear()
                    steps = drive(make("gather_wood", {"count": 1, "night_start": night}), ex, state)

                self.assertEqual([c.args[0] for c in craft.call_args_list], ["stone_pickaxe"])
                self.assertEqual([(s["op"], s["result"]["tool"]) for s in steps], [("dig", None)])
                self.assertFalse(any(op == "find_blocks" and args["types"] == ["crafting_table"]
                                     for op, args in world.calls))
                self.assertEqual((state.count("oak_log"), state.count("crafting_table")), (2, 1))

    def test_gather_wood_falls_back_after_first_timeout_and_keeps_the_placed_table(self):
        for night in (False, True):
            with self.subTest(night=night):
                log = (62, 64, 10)
                world = _StarterFieldWorld(
                    blocks={log: "oak_log"}, items={"crafting_table": 1, "oak_log": 1, "cobblestone": 3},
                )
                world.st.update(on_ground=True, is_day=not night, time_of_day=15000 if night else 6000)
                ex, state = world.session()
                skill = make("gather_wood", {"count": 1, "night_start": night})
                craft = world.craft

                def fail_axe(item, *args, **kwargs):
                    if item == "stone_axe":
                        raise ApiError("window_timeout", "Event windowOpen did not fire within timeout of 20000ms")
                    return craft(item, *args, **kwargs)

                with patch.object(world, "craft", side_effect=fail_axe) as request, patch("mcagent.skills.recipes.time.sleep"):
                    steps = drive(skill, ex, state)

                self.assertEqual([c.args[0] for c in request.call_args_list], ["oak_planks", "stick", "stone_axe"])
                self.assertEqual([s["op"] for s in steps], ["craft", "craft", "place", "craft", "dig"])
                self.assertEqual(steps[-2]["error_code"], "window_timeout")
                self.assertEqual((steps[-1]["result"]["dug"], steps[-1]["result"]["tool"]), ("oak_log", None))
                table = tuple(steps[2]["result"]["pos"])
                self.assertEqual(world.blocks[table], "crafting_table")
                self.assertIn(table, memo_for(state).stations("crafting_table"))
                self.assertEqual((state.count("oak_log"), state.count("stick"), state.count("stone_axe")), (1, 4, 0))
                self.assertEqual(skill.verify_done(state, {"oak_log": 1}), "")
                self.assertTrue(memo_for(state).is_blocked(table, category="station"))
                self.assertEqual(craft_window_backoff_reason(state, "stone_axe"), "")

    def test_gather_wood_does_not_swallow_safety_preemption_with_timeout_cause(self):
        world = _StarterFieldWorld(
            blocks={(62, 64, 10): "oak_log", (65, 64, 10): "crafting_table"},
            items={"stick": 2, "cobblestone": 3},
        )
        world.st["on_ground"] = True
        ex, state = world.session()

        def preempt(*args, **kwargs):
            ex.emergency("近敌")
            raise ApiError("window_timeout", "windowOpen")

        with patch.object(world, "craft", side_effect=preempt), patch("mcagent.skills.recipes.time.sleep"):
            with self.assertRaisesRegex(Replan, "动作被安全层抢占"):
                drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(craft_window_backoff_reason(state, "stone_axe"), "")

    def test_gather_wood_rechecks_context_after_craft_window_timeout(self):
        for night, status, preempt in (
            (False, {"dimension": "the_nether"}, False),
            (False, {"in_water": True}, False),
            (False, {}, True),
            (True, {"nearest_hostile": {"name": "zombie", "dist": 10}}, False),
        ):
            with self.subTest(night=night, status=status, preempt=preempt):
                world = _StarterFieldWorld(
                    blocks={(62, 64, 10): "oak_log", (65, 64, 10): "crafting_table"},
                    items={"stick": 2, "cobblestone": 3},
                )
                world.st.update(on_ground=True, is_day=not night, time_of_day=15000 if night else 6000)
                ex, state = world.session()
                flow = make("gather_wood", {"count": 1, "night_start": night}).run(ex, state)

                def change_context():
                    yield next(flow)
                    world.st.update(status)
                    if preempt:
                        ex.emergency("近敌")
                    yield from flow

                with patch.object(world, "craft", side_effect=ApiError("window_timeout", "windowOpen")):
                    with patch("mcagent.skills.recipes.time.sleep"), self.assertRaises(Replan):
                        drive(change_context(), ex)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(state.count("oak_log"), 0)

    def test_gather_wood_uses_no_materials_when_there_is_no_table(self):
        world = _StarterFieldWorld(blocks={(62, 64, 10): "oak_log"}, items={"oak_log": 1, "cobblestone": 3})
        ex, state = world.session()

        steps = drive(make("gather_wood", {"count": 1}), ex, state)

        self.assertEqual([s["op"] for s in steps], ["dig"])
        self.assertEqual(state.count("oak_log"), 2)

    def test_mine_stone_leaves_temporary_table_when_hostile_appears(self):
        world = _StarterFieldWorld(
            blocks=_STARTER_STONE_FACE,
            items={"wooden_pickaxe": 1, "crafting_table": 1, "stick": 2, "cobblestone": 3},
        )
        ex, state = world.session()
        craft = world.craft

        def craft_with_hostile(item, count, *, stop_on=None):
            result = craft(item, count, stop_on=stop_on)
            # 模拟合成后安全监视器观察到新的近身目标。
            world.st["nearest_hostile"] = {"name": "zombie", "dist": 7}
            state.refresh_status(world, max_age_s=0)
            return result

        with patch.object(world, "craft", side_effect=craft_with_hostile):
            steps = drive(make("mine_stone", {"count": 3}), ex, state)

        table, = [tuple(s["result"]["pos"]) for s in steps if s["op"] == "place"]
        self.assertFalse(any(s["op"] == "dig" and tuple(s["pos"]) == table for s in steps))
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertIn(table, memo_for(state).stations("crafting_table"))
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("crafting_table"), 0)

    def test_craft_stone_pickaxe_adds_axe_at_same_table_when_six_cobble_remain(self):
        world = _StarterFieldWorld(
            items={"crafting_table": 1, "stick": 2, "oak_planks": 2, "cobblestone": 9},
        )
        ex, state = world.session()
        origin = tuple(state.pos)

        steps = drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)

        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"], ["stone_pickaxe", "stick", "stone_axe"])
        table, = [tuple(s["result"]["pos"]) for s in steps if s["op"] == "place"]
        self.assertEqual(world.tool_crafts, [("stone_pickaxe", table, origin), ("stone_axe", table, origin)])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("stone_axe"), 1)
        self.assertEqual(state.count("cobblestone"), 3)


if __name__ == "__main__":
    unittest.main()
