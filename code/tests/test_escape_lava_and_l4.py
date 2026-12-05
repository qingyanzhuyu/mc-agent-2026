"""C-1505：矿梯 control 爬升后的同格居中不再误触 L4；2 格高矿道遇岩浆能拿到跳离朝向。

两处回归：
1. `return_to_surface` 用 dig+control 沿矿梯爬升时间隔发同格居中 `move_to`。旧逻辑只把
   `move_to` 喂给破局 L4 计数，control 推进的十几格位移被无视，三次居中就误报 L4。
2. `_lava_jump_heading` 旧实现要求脚格上方 y+2/y+3 全空，任何 2 格高矿道恒返回 None，
   bot 站在岩浆里 0 动作烧死。
"""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision
from mcagent.skills import Skill, rec
from mcagent.skills.escape import _lava_jump_heading
from mcagent.skills.testing import GridWorld
from tests.test_cooldown_state_machine import _FakeClock
from tests.test_loop_soak import RichGridWorld


class LadderWorld(RichGridWorld):
    """矿梯替身：每次 control 前进爬升一格，回执按 §4.16 带 pos。"""

    def control(self, *, forward=None, back=None, left=None, right=None, jump=None, sneak=None,
                sprint=None, yaw=None, pitch=None, hit=None, hit_interval_ms=None, ms=None,
                wait=None, stop_on=None) -> dict:
        self.calls.append(("control", {"forward": forward, "jump": jump, "ms": ms}))
        if forward:
            self.st["pos"][1] += 1.0
            self.st["on_ground"] = False
        return {"ok": True, "moved": 1 if forward else 0, "pos": list(self.st["pos"]),
                "on_ground": self.st["on_ground"]}


class LadderClimbSkill(Skill):
    """照 return_to_surface 的真机形态：control 爬升一格后同格居中一次。"""

    name = "return_to_surface"

    def run(self, ex, state):
        for _ in range(5):
            yield rec("control", ex.control(forward=True, jump=True, ms=200))
            st = state.refresh_status(ex.client, max_age_s=0, force_network=True)
            x, y, z = st["pos"]
            center = [math.floor(x) + 0.5, float(math.floor(y)), math.floor(z) + 0.5]
            yield rec("move_to", ex.move_to(pos=center), pos=center)


class BreakoutL4ReceiptTests(unittest.TestCase):
    def run_loop(self, skill_factory):
        clock = _FakeClock(initial=0)
        world = LadderWorld()
        world.st.update(ready=True, on_ground=True, is_day=True, time_of_day=3000,
                        dimension="overworld")
        ex, state = world.session()
        planner = CampaignPlanner(strategy="legacy", clock=clock)
        cfg = LoopConfig(enable_monitor=False, enable_roadside_scan=False,
                         idle_sleep_s=0, max_steps=10)
        loop = MainLoop(world, state, ex, planner, config=cfg,
                        clock=clock, sleep=clock.sleep, log=lambda *_: None)
        incidents: list[tuple[int, dict]] = []
        loop._breakout.incident = lambda level, detail: incidents.append((level, detail))
        with patch.object(planner, "select", side_effect=lambda *_: PlanDecision(skill_factory(), "rule", "ladder")), \
                patch.object(planner, "record_skill_outcome", wraps=planner.record_skill_outcome):
            loop.run()
        return world, incidents

    def test_control_climb_resets_l4_before_same_cell_centering(self):
        world, incidents = self.run_loop(LadderClimbSkill)
        self.assertEqual([], [detail for level, detail in incidents if level == 4])
        self.assertEqual(5, sum(1 for name, _ in world.calls if name == "control"))
        self.assertEqual(5, sum(1 for name, _ in world.calls if name == "move_to"))

    def test_stationary_control_pulses_do_not_trip_l4(self):
        class StationarySkill(Skill):
            name = "return_to_surface"

            def run(self, ex, state):
                for _ in range(4):
                    yield rec("control", ex.control(jump=True, ms=200))

        world, incidents = self.run_loop(StationarySkill)
        self.assertEqual([], [detail for level, detail in incidents if level == 4])
        self.assertGreaterEqual(sum(1 for name, _ in world.calls if name == "control"), 4)


    def test_blocked_control_does_not_reset_genuine_l4_count(self):
        class CenteringSkill(Skill):
            name = "return_to_surface"

            def run(self, ex, state):
                st = state.refresh_status(ex.client, max_age_s=0, force_network=True)
                x, y, z = st["pos"]
                center = [math.floor(x) + 0.5, float(math.floor(y)), math.floor(z) + 0.5]
                yield rec("move_to", ex.move_to(pos=center), pos=center)
                yield rec("move_to", ex.move_to(pos=center), pos=center)
                yield rec("control", ex.control(jump=True, ms=200))  # 位移 0：不能清零
                yield rec("move_to", ex.move_to(pos=center), pos=center)

        world, incidents = self.run_loop(CenteringSkill)
        self.assertIn(4, [level for level, _ in incidents])


class LavaJumpHeadingTests(unittest.TestCase):
    """`st["pos"]` 在 y=64 的矿道里；岸格取同层/上阶两种。"""

    def tunnel(self, ceiling_y: int, *, feet_lava: bool = True) -> GridWorld:
        blocks = {}
        for x in (0, 1):
            blocks[(x, 63, 0)] = "stone"
            blocks[(x, 64, 0)] = "lava" if feet_lava else "air"
            blocks[(x, 65, 0)] = "air"
            blocks[(x, 66, 0)] = "stone" if ceiling_y <= 66 else "air"
            blocks[(x, ceiling_y, 0)] = "stone"
        return GridWorld(pos=(0.5, 64.0, 0.5), blocks=blocks)

    def heading(self, world, shore):
        ex, state = world.session()
        return _lava_jump_heading(ex, state.st, shore, "overworld")

    def test_two_high_tunnel_same_level_dry_shore_returns_heading(self):
        world = self.tunnel(ceiling_y=66)
        yaw = self.heading(world, (2, 64, 0))
        self.assertIsNotNone(yaw, "2 格高矿道同层干岸不应再因 y+2 是顶板而返回 None")
        self.assertAlmostEqual(-math.pi / 2, yaw)

    def test_two_high_tunnel_upper_shore_still_rejected(self):
        world = self.tunnel(ceiling_y=66)
        world.blocks[(1, 64, 0)] = "stone"  # 上阶踏面；y+2 是顶板，跳不上去
        self.assertIsNone(self.heading(world, (1, 65, 0)))

    def test_three_high_tunnel_upper_shore_returns_heading(self):
        world = self.tunnel(ceiling_y=67)
        world.blocks[(1, 64, 0)] = "stone"
        yaw = self.heading(world, (1, 65, 0))
        self.assertIsNotNone(yaw, "3 格高矿道上阶只需 y+2 净空")


if __name__ == "__main__":
    unittest.main()
