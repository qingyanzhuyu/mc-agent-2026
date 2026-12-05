"""C-1521：安全层秒停同一技能时按技能/目标/区块冷却，不再无限重派。

实局 ep-000956 第 976~1153 秒：`smelt_iron` 被安全层 0 秒开、0 秒停，重复 8940 次，
177 秒里调接口 62255 次后掉线。根因是安全暂停分支把秒败计数清零后立刻重派同一技能，
既不走普通失败冷却，也没有通用兜底。
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop import LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision
from mcagent.skills import Skill
from mcagent.skills import base as skill_base
from mcagent.skills.iron import SmeltSafetyInterrupted
from tests.test_loop_soak import RichGridWorld
from tests.test_safety_intent_loop import _FakeClock


class _PausedPlanner:
    """模拟规则层没看冷却时的最坏情况：反复派发会被安全层秒停的技能。"""

    def __init__(self, *skill_classes: type[Skill]) -> None:
        self.skill_classes = skill_classes
        self.selects = 0

    def select(self, state, recent_failures):
        self.selects += 1
        skill_cls = self.skill_classes[(self.selects - 1) % len(self.skill_classes)]
        return PlanDecision(skill_cls(), "rule", "测试：安全层秒停")

    def release_skill_materials(self) -> None:
        pass


class SafetyPauseCooldownTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = _FakeClock(initial=0.0)
        self.world = RichGridWorld()
        self.world.st.update(dimension="overworld", time_of_day=1000, is_day=True)
        self.ex, self.state = self.world.session()
        self.addCleanup(skill_base._COOLDOWN.clear)

    def _run(self, *skill_classes: type[Skill], max_seconds: float):
        planner = _PausedPlanner(*skill_classes)
        cfg = LoopConfig(max_seconds=max_seconds, idle_sleep_s=0.2, enable_monitor=False,
                         enable_roadside_scan=False)
        loop = MainLoop(self.world, self.state, self.ex, planner, config=cfg,
                        clock=self.clock, sleep=self.clock.sleep, log=lambda *_: None)
        with patch("mcagent.loop.engine.time.monotonic", self.clock), \
                patch("mcagent.skills.base.time.time", self.clock):
            result = loop.run()
        return loop, planner, result

    def _skill_class(self, runs: list[Skill], delay: float, reasons: list[str], name: str = "paused_work"):
        clock = self.clock

        class Paused(Skill):
            def run(self, ex, state):
                runs.append(self)
                clock.sleep(delay)
                raise SmeltSafetyInterrupted(reasons[(len(runs) - 1) % len(reasons)])

        Paused.name = name
        Paused.goal = f"test:{name}"
        Paused.cooldown_s = 30.0
        return Paused

    def test_third_fast_safety_pause_cools_skill_and_blocks_redispatch(self):
        runs: list[Skill] = []
        skill_cls = self._skill_class(runs, 0.05, ["临时熔炉已失去安全干地站位"])
        loop, planner, result = self._run(skill_cls, max_seconds=2.0)

        self.assertEqual(len(runs), 3, "第 4 次起应被安全暂停冷却挡住")
        self.assertGreater(planner.selects, 3, "冷却期间仍交回规划重新选目标")
        self.assertEqual(len(loop._safety_pause_cooldowns), 1)
        until = next(iter(loop._safety_pause_cooldowns.values()))
        self.assertGreater(until, self.clock())
        self.assertLessEqual(until - self.clock(), 15.0)
        self.assertEqual(result.stop_reason, "max_seconds_reached")
        skill = skill_cls()
        self.assertIn(skill.cooldown_key(self.state), skill_base._COOLDOWN,
                      "技能级冷却也要写入，让规划层换目标")

    def test_alternating_paused_skills_each_reach_the_cooldown(self):
        runs: list[Skill] = []
        for_a = self._skill_class(runs, 0.05, ["临时熔炉已失去安全干地站位"], name="paused_a")
        for_b = self._skill_class(runs, 0.05, ["临时熔炉已失去安全干地站位"], name="paused_b")
        loop, _, _ = self._run(for_a, for_b, max_seconds=2.0)

        self.assertEqual([skill.name for skill in runs],
                         ["paused_a", "paused_b", "paused_a", "paused_b", "paused_a", "paused_b"])
        self.assertEqual(len(loop._safety_pause_cooldowns), 2, "两个技能各自累计到 3 次后都要冷却")

    def test_different_pause_reasons_do_not_accumulate(self):
        runs: list[Skill] = []
        skill_cls = self._skill_class(runs, 0.05, ["原因甲", "原因乙"])
        loop, _, _ = self._run(skill_cls, max_seconds=1.0)

        self.assertGreater(len(runs), 3, "原因不同不应触发冷却")
        self.assertEqual(loop._safety_pause_cooldowns, {})

    def test_slow_pause_over_one_second_does_not_accumulate(self):
        runs: list[Skill] = []
        skill_cls = self._skill_class(runs, 1.2, ["临时熔炉已失去安全干地站位"])
        loop, _, _ = self._run(skill_cls, max_seconds=3.0)

        self.assertGreaterEqual(len(runs), 2)
        self.assertEqual(loop._safety_pause_cooldowns, {})
        self.assertEqual(loop._safety_pause_streaks, {})


if __name__ == "__main__":
    unittest.main()
