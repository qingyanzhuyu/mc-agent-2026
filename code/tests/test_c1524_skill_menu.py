"""C-1524：模型技能菜单只列真能启动的技能；被拒一次时带原因重选一次。"""
from __future__ import annotations

import json
import unittest

import mcagent.skills  # noqa: F401  先初始化 skills，避免 planner→skills→loop 的既有循环导入
from mcagent.planner import skill_choice
from mcagent.planner.llm import LLMClient
from mcagent.runtime import State
from mcagent.skills import Param, Skill
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.safety_escape import EmergencyEscape


class ToggleSkill(Skill):
    name = "toggle"
    description = "测试用开关技能"
    params = {
        "mode": Param(str, "模式", choices=("a", "b")),
        "force": Param(bool, "强制", default=True),
    }
    goal = "test:toggle:{mode}"
    verified = "offline"

    def can_start(self, state) -> bool:
        return self.args["mode"] == "b" and self.args["force"] is True

    def run(self, ex, state):
        if False:
            yield


class BlockedSkill(Skill):
    name = "blocked"
    description = "永远缺原料"
    goal = "test:blocked"
    verified = "offline"

    @classmethod
    def blocked(cls, state) -> str:
        return "缺原料"

    def run(self, ex, state):
        if False:
            yield


def _state() -> State:
    state = State()
    state.set_status({
        "ready": True, "alive": True, "health": 20, "food": 20,
        "pos": [0.5, 64.0, 0.5], "dimension": "overworld",
        "on_ground": True, "is_day": True, "time_of_day": 1000,
    })
    state.set_inventory({"items": []})
    return state


class StartableMenuTests(unittest.TestCase):
    def setUp(self) -> None:
        _COOLDOWN.clear()
        self.addCleanup(_COOLDOWN.clear)
        self.state = _state()

    def test_model_menu_hides_blocked_skills_and_emergency_escape(self) -> None:
        registry = {cls.name: cls for cls in (BlockedSkill, EmergencyEscape)}
        text = skill_choice.menu(self.state, registry, "offline")
        self.assertNotIn("blocked", text)
        self.assertNotIn("emergency_escape", text)
        self.assertIn("- （无）", text)
        self.assertFalse(skill_choice.has_ready_skill(self.state, registry, "offline"))

        diagnostic = skill_choice.menu(self.state, registry, "offline", include_held=True)
        self.assertIn("- blocked：缺原料", diagnostic)
        self.assertIn("当前无紧急安全风险", diagnostic)

    def test_menu_advertises_only_startable_parameter_values(self) -> None:
        registry = {"toggle": ToggleSkill}
        text = skill_choice.menu(self.state, registry, "offline")
        self.assertIn("- toggle(mode: b, force: 必须 true)", text)
        self.assertNotIn("mode: a|b", text)

        ok, errors = skill_choice.validate_choice(
            {"skill": "toggle", "args": {"mode": "a", "force": True}},
            self.state, registry, "offline")
        self.assertFalse(ok)
        self.assertIn("当前可启动的取值", errors[-1])
        self.assertIn("mode: b", errors[-1])

        skill = skill_choice.from_choice(
            {"skill": "toggle", "args": {"mode": "b"}}, self.state, registry, "offline")
        self.assertIsInstance(skill, ToggleSkill)

    def test_wrong_or_extra_parameter_gets_the_legal_signature_back(self) -> None:
        registry = {"toggle": ToggleSkill}
        ok, errors = skill_choice.validate_choice(
            {"skill": "toggle", "args": {"mode": "b", "radius": 3}},
            self.state, registry, "offline")
        self.assertFalse(ok)
        self.assertTrue(any("不认识这些参数" in error for error in errors))
        self.assertTrue(any("当前可用的参数写法" in error for error in errors))


class RejectionRetryTests(unittest.TestCase):
    def setUp(self) -> None:
        _COOLDOWN.clear()
        self.addCleanup(_COOLDOWN.clear)
        self.state = _state()

    def _llm(self, replies: list[str], prompts: list[str]) -> LLMClient:
        def poster(_url, _headers, data, _timeout, _proxy):
            prompts.append(json.loads(data)["messages"][-1]["content"])
            return 200, json.dumps({
                "choices": [{"message": {"content": replies.pop(0)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            })
        return LLMClient(key="k", fast_proxy="", poster=poster, log=None)

    def test_first_rejection_is_retried_with_reason_then_falls_back(self) -> None:
        prompts: list[str] = []
        usage: dict[str, int] = {}
        llm = self._llm([json.dumps({"skill": "ghost"}), json.dumps({"skill": "ghost"})], prompts)
        chosen, errors, used = skill_choice.choose(
            llm, "hp=20", self.state, registry={"toggle": ToggleSkill},
            min_verified="offline", attempts=1, usage_out=usage)
        self.assertIsNone(chosen)
        self.assertEqual(used, 2)
        self.assertEqual(len(prompts), 2)
        self.assertIn("上次输出被校验拒绝", prompts[1])
        self.assertIn("必须是以下之一", prompts[1])
        self.assertTrue(errors)
        self.assertEqual(usage["total_tokens"], 24)

    def test_retry_recovers_with_a_legal_parameter(self) -> None:
        prompts: list[str] = []
        llm = self._llm([
            json.dumps({"skill": "toggle", "args": {"mode": "a", "force": True}}),
            json.dumps({"skill": "toggle", "args": {"mode": "b", "force": True}}),
        ], prompts)
        chosen, _errors, used = skill_choice.choose(
            llm, "hp=20", self.state, registry={"toggle": ToggleSkill},
            min_verified="offline", attempts=1)
        self.assertIsInstance(chosen, ToggleSkill)
        self.assertEqual((chosen.args["mode"], used), ("b", 2))
        self.assertIn("当前可启动的取值", prompts[1])

    def test_unparseable_reply_is_retried_once(self) -> None:
        prompts: list[str] = []
        llm = self._llm([
            "这不是 JSON",
            json.dumps({"skill": "toggle", "args": {"mode": "b"}}),
        ], prompts)
        chosen, _errors, used = skill_choice.choose(
            llm, "hp=20", self.state, registry={"toggle": ToggleSkill},
            min_verified="offline", attempts=1)
        self.assertIsInstance(chosen, ToggleSkill)
        self.assertEqual(used, 2)
        self.assertIn("找不到合法 JSON", prompts[1])


if __name__ == "__main__":
    unittest.main()
