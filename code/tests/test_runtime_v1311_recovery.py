"""v1.3.11 故障注入与恢复单测（verified: offline，零网络）。

覆盖四项 cherry-pick 能力及其边界：
1. `SafetyMonitor._check_support()` 与 `State.patch_action()` 的速度感知与状态清洗；
2. `Executor.stop()` 在 `released=False` 下的 `ApiError("busy")` 传播与 `emergency()` 拦截；
3. `State.last_hurt_source()` 的最新伤害源读取、`spawn`/`death` 清零与无效字段防御；
4. `nav.dig_with_recovery()`、`gather_wood`/`mine_stone` 集成及 `nav.py` 既有原语回归守护；
5. `_craft_with_space()` 与 `CraftGear` 的 `no_window` 遗忘工作台及 `inventory_full` 谨慎吃食腾位。
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Optional
import unittest
from unittest.mock import Mock, patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.policy import PlanDecision
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.loop.starter_skills import KNOWN_TABLES, _craft_with_space, has_known_table
from mcagent.loop.tape import ReplayClient
from mcagent.runtime import EnvBlocked, Executor, Replan, RuntimeConfig, SafetyMonitor, State
from mcagent.skills import make, nav
from mcagent.skills.base import _COOLDOWN, failure
from mcagent.skills.recipes import craft_recipe
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class _MonitorFakeClient:
    def __init__(self) -> None:
        self.st: dict[str, Any] = {
            "ready": True,
            "alive": True,
            "health": 20,
            "pos": [0.5, 64.0, 0.5],
            "on_ground": True,
            "dimension": "overworld",
        }
        self.blocks: dict[tuple[int, int, int], str] = {}
        self.block_calls: list[list[int]] = []
        self.stops = 0
        self.stop_result: Any = {"stopped": True, "released": True, "wait_ms": 0}
        self.evs: list[dict[str, Any]] = []

    def status(self) -> dict[str, Any]:
        return copy.deepcopy(self.st)

    def inventory(self) -> dict[str, Any]:
        return {"items": []}

    def events(self, **kwargs: Any) -> dict[str, Any]:
        evs, self.evs = self.evs, []
        return {"events": evs, "last_seq": kwargs.get("since", 0) + len(evs)}

    def get_block(self, pos: list[int]) -> dict[str, Any]:
        self.block_calls.append(list(pos))
        return {"name": self.blocks.get(tuple(pos), "air")}

    def stop(self) -> Any:
        self.stops += 1
        return self.stop_result


class _DigRecoveryWorld(RichGridWorld):
    """支持 `dig_unconfirmed` 注入、`rng` 记录与自定义状态钩子的离线测试世界。"""

    def __init__(
        self,
        pos=(0.5, 64.0, 0.5),
        blocks: Optional[dict] = None,
        items: Optional[dict] = None,
    ) -> None:
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st["dimension"] = "overworld"
        self.dig_errors: list[Any] = []
        self.move_calls: list[dict[str, Any]] = []
        self.on_move_to: Optional[Any] = None

    def dig(self, pos, collect=True, *, stop_on=None) -> dict:
        if self.dig_errors:
            err = self.dig_errors.pop(0)
            if err is not None:
                self.calls.append(("dig", {"pos": list(pos), "error": getattr(err, "code", str(err))}))
                raise err
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None) -> dict:
        self.move_calls.append({"x": x, "y": y, "z": z, "pos": list(pos) if pos is not None else None, "rng": rng})
        if self.on_move_to is not None:
            return self.on_move_to(pos=pos, rng=rng)
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)


class _CraftRecoveryWorld(RichGridWorld):
    """支持 `no_window`/`inventory_full` 故障注入与槽位/附魔/命名控制的测试世界。"""

    def __init__(
        self,
        pos=(0.5, 64.0, 0.5),
        blocks: Optional[dict] = None,
        items: Optional[dict] = None,
        *,
        inv_entries: Optional[list[dict[str, Any]]] = None,
        empty_slots: int = 10,
        food: int = 20,
    ) -> None:
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st["dimension"] = "overworld"
        self.st["food"] = food
        self.empty_slots = empty_slots
        self.inv_entries: Optional[list[dict[str, Any]]] = copy.deepcopy(inv_entries)
        self.craft_errors: list[Any] = []

    def inventory(self, timeout: float = 10) -> dict:
        if self.inv_entries is None:
            base = super().inventory(timeout=timeout)
            base["empty_slots"] = self.empty_slots
            return base
        return {
            "items": [copy.deepcopy(e) for e in self.inv_entries if e.get("count", 0) > 0],
            "empty_slots": self.empty_slots,
        }

    def craft(self, item, count=1, *, stop_on=None) -> dict:
        if self.craft_errors:
            err = self.craft_errors.pop(0)
            if err is not None:
                self.calls.append(("craft", {"item": item, "count": count, "error": getattr(err, "code", str(err))}))
                raise err
        return super().craft(item, count=count, stop_on=stop_on)

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None) -> dict:
        if self.inv_entries is None:
            before = self.items.get(item, 0)
            res = super().use_item(item, target=target, ms=ms, timeout_ms=timeout_ms, source=source, stop_on=stop_on)
            if before > 0 and self.items.get(item, 0) == 0:
                self.empty_slots += 1
            return res

        self.calls.append(("use_item", {"item": item}))
        for entry in self.inv_entries:
            if entry.get("name") == item and entry.get("count", 0) > 0:
                entry["count"] -= 1
                if entry["count"] == 0:
                    self.empty_slots += 1
                self.st["food"] = min(20, int(self.st.get("food", 20)) + 6)
                return {"used": item, "food": self.st["food"]}
        raise ApiError("missing_item", f"背包没有 {item}")


class _SlottedCraftWorld(RichGridWorld):
    """模拟满包静默空合成，可注入全额扣料故障。"""

    def __init__(self, items: dict[str, int], *, food: int = 20, debit_when_full: bool = False) -> None:
        slots = sum((count + 63) // 64 for count in items.values())
        super().__init__(blocks={(2, 64, 0): "crafting_table"},
                         items={**items, "coal": (36 - slots) * 64})
        self.st.update(dimension="overworld", food=food)
        self.debit_when_full = debit_when_full

    def inventory(self, timeout: float = 10) -> dict:
        stacks = [
            (name, min(64, count - offset))
            for name, count in self.items.items()
            for offset in range(0, count, 64)
        ]
        return {
            "items": [{"name": name, "count": count, "slot": i} for i, (name, count) in enumerate(stacks)],
            "empty_slots": 36 - len(stacks),
        }

    def craft(self, item, count=1, *, stop_on=None) -> dict:
        if not self.debit_when_full and self.inventory()["empty_slots"] == 0:
            return {"crafted": item, "gained": 0}
        before = self.items.get(item, 0)
        if item in ("iron_pickaxe", "diamond_pickaxe"):
            material = "iron_ingot" if item == "iron_pickaxe" else "diamond"
            self.calls.append(("craft", {"item": item, "count": count}))
            if self.items.get(material, 0) < 3 or self.items.get("stick", 0) < 2:
                raise ApiError("missing_ingredients", f"need 3 {material} + 2 sticks")
            self.items[material] -= 3
            self.items["stick"] -= 2
            self.items[item] = before + 1
            result = {"crafted": item, "gained": 1, "used_table": True}
        else:
            result = super().craft(item, count=count, stop_on=stop_on)
        if self.inventory()["empty_slots"] < 0:
            self.items[item] = before
            return {**result, "gained": 0}
        return result

    def drop(self, item, count=1, *, stop_on=None) -> dict:
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"inventory": dict(self.items)}


class StatusCoalescingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 100.0
        clock = patch("mcagent.runtime.time.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.status = {
            "ready": True, "alive": True, "on_ground": True,
            "pos": [0.5, 64.0, 0.5], "velocity": [0, 0, 0], "health": 20,
        }
        self.client = Client(Config("http://offline.invalid", "", "", token_file=""))
        self.client.call = Mock(side_effect=lambda *_args, **_kw: copy.deepcopy(self.status))
        self.addCleanup(self.client.session.close)
        self.state = State(RuntimeConfig())

    def refresh(self, **kwargs) -> dict:
        return self.state.refresh_status(self.client, max_age_s=0, **kwargs)

    def test_four_reads_in_twenty_ms_reuse_only_the_unmodified_response(self) -> None:
        first = self.refresh()
        first["pos"][1] = -64
        for self.now in (100.005, 100.012, 100.020):
            self.assertEqual(self.refresh(), self.status)
        self.client.call.assert_called_once_with("status", method="GET", timeout=10)
        self.status["pos"][1] = 63
        self.now = 100.081
        self.assertEqual(self.refresh()["pos"][1], 63)
        self.assertEqual(self.client.call.call_count, 2)

    def test_epoch_force_and_safety_intent_each_require_network(self) -> None:
        self.refresh()
        self.state.bump_action_epoch()
        self.refresh()
        self.refresh(force_network=True)
        self.state.set_safety_intent({"kind": "flee", "severity": "urgent"})
        self.refresh()
        self.assertEqual(self.client.call.call_count, 4)

    def test_moving_unsafe_or_unready_status_is_never_reused(self) -> None:
        for key, unsafe in (
            ("on_ground", False), ("ready", False), ("alive", False), ("in_water", True),
            ("submerged", True), ("in_lava", True), ("on_fire", True), ("in_vehicle", {"id": 1}),
            ("held_controls", {"keys": ["forward"]}), ("jumping", True), ("velocity", [1, 0, 0]),
        ):
            with self.subTest(key=key):
                baseline = self.status
                self.status = {**baseline, key: unsafe}
                self.state = State(RuntimeConfig())
                self.client.call.reset_mock()
                self.refresh()
                self.assertEqual(self.refresh(), self.status)
                self.assertEqual(self.client.call.call_count, 2)
                self.status = baseline

    def test_fake_client_and_config_zero_preserve_zero_ttl(self) -> None:
        with patch.dict("os.environ", {"MC_STATUS_COALESCE_S": "0"}):
            self.state = State()
        self.refresh()
        self.refresh()
        self.assertEqual(self.client.call.call_count, 2)
        fake = Mock(spec=Client)
        fake.status.return_value = copy.deepcopy(self.status)
        self.state = State(RuntimeConfig())
        for _ in range(2):
            self.state.refresh_status(fake, max_age_s=0)
        self.assertEqual(fake.status.call_count, 2)

    def test_actions_require_fresh_status_during_and_after_the_request(self) -> None:
        for action, path in (
            (lambda ex: ex.dig([3, 64, 0]), "dig"),
            (lambda ex: ex.move_to(pos=[2, 64, 0]), "move_to"),
            (lambda ex: ex.posture(sneak=True), "posture"),
            (lambda ex: ex.stop(), "stop"),
            (lambda ex: ex.client.disconnect(), "disconnect"),
            (lambda ex: ex.client.connect(), "connect"),
        ):
            with self.subTest(path=path):
                self.state = State(RuntimeConfig())
                ex = Executor(self.client, self.state, log=lambda *_: None)

                def respond(route, *args, **kwargs):
                    if route == "status":
                        return copy.deepcopy(self.status)
                    self.assertEqual(route, path)
                    self.refresh()
                    self.refresh()
                    return {}

                self.client.call = Mock(side_effect=respond)
                self.refresh()
                action(ex)
                self.refresh()
                self.assertEqual(
                    [call.args[0] for call in self.client.call.call_args_list],
                    ["status", path, "status", "status", "status"],
                )

    def test_read_that_raced_a_hurt_event_cannot_seed_coalescing(self) -> None:
        self.state._consume_events({"events": []})  # Drain startup history.
        self.refresh()

        def status_with_hurt(*args, **kwargs):
            self.state._consume_events({"events": [{"type": "hurt", "seq": 1}], "last_seq": 1})
            return copy.deepcopy(self.status)

        self.client.call.side_effect = status_with_hurt
        self.refresh(force_network=True)
        self.client.call.side_effect = lambda *_args, **_kw: {**self.status, "health": 17}
        self.state._take_safety_wake()
        self.assertEqual(self.refresh()["health"], 17)

    def test_continuous_monitor_forces_network(self) -> None:
        self.refresh()
        ex = Executor(self.client, self.state, log=lambda *_: None)
        monitor = SafetyMonitor(self.client, self.state, ex, continuous=True)
        self.state.set_inventory({"inventory": {}})
        monitor.tick()
        self.assertEqual([call.args[0] for call in self.client.call.call_args_list],
                         ["status", "status", "events"])

    def test_unread_event_backlog_requires_network_until_drained(self) -> None:
        self.refresh()
        self.state._consume_events({"events": [], "has_more": True})
        self.refresh()
        self.refresh()
        self.assertEqual(self.client.call.call_count, 3)
        self.state._consume_events({"events": [], "has_more": False})
        self.refresh()
        self.assertEqual(self.client.call.call_count, 3)

    def test_replay_respects_recorded_status_calls(self) -> None:
        for n_status in (1, 2):
            with self.subTest(n_status=n_status):
                self.state = State(RuntimeConfig())
                tape = [{"path": "status", "result": self.status}] * n_status
                tape.append({"path": "get_block", "result": {"name": "stone"}})
                replay = ReplayClient(tape, state=self.state)
                self.addCleanup(replay.session.close)
                for _ in range(2):
                    self.assertEqual(self.state.refresh_status(replay, max_age_s=0), self.status)
                self.assertEqual(replay.call("get_block")["name"], "stone")


class SupportAndPatchActionTests(unittest.TestCase):
    def _new_monitor(self):
        c = _MonitorFakeClient()
        s = State(replace(RuntimeConfig(), stop_cooldown_s=10))
        ex = Executor(c, s, log=lambda *_: None)
        mon = SafetyMonitor(c, s, ex)
        return c, s, ex, mon

    def _tick(self, c: _MonitorFakeClient, s: State, mon: SafetyMonitor, **status: Any) -> Optional[dict]:
        c.st.update(status)
        s.status_at = float("-inf")
        return mon.tick()

    def test_negative_velocity_off_ground_detects_falling_on_first_sample(self) -> None:
        for void_guard in (False, True):
            with self.subTest(void_guard=void_guard):
                c, s, _, mon = self._new_monitor()
                if void_guard:
                    s.set_risk_context(void_guard=True)
                self.assertIsNone(mon._last_y)
                self._tick(c, s, mon, pos=[0.5, 65.0, 0.5], on_ground=False, velocity=[0.0, -0.4, 0.0])
                self.assertEqual(c.stops, 1)
                self.assertIsNotNone(s.safety_intent)
                self.assertEqual(s.safety_intent["kind"], "void_risk")

    def test_negative_velocity_on_ground_does_not_misclassify_as_falling(self) -> None:
        # 普通干地落地残余负速度
        c, s, _, mon = self._new_monitor()
        self._tick(c, s, mon, pos=[0.5, 64.0, 0.5], on_ground=True, velocity=[0.0, -0.5, 0.0])
        self.assertEqual(c.stops, 0)
        self.assertIsNone(s.safety_intent)
        self.assertEqual(s.get_support(), {})

        # void_guard=True 下单格桥 AABB 外探支撑同样不能误判坠落
        c2, s2, _, mon2 = self._new_monitor()
        s2.set_risk_context(void_guard=True)
        c2.blocks = {(-47, 63, 102): "air", (-46, 63, 102): "dirt"}
        self._tick(
            c2,
            s2,
            mon2,
            pos=[-46.3, 64.0, 102.5],
            on_ground=True,
            sneaking=False,
            velocity=[0.0, -0.5, 0.0],
        )
        self.assertEqual(c2.stops, 0)
        self.assertIsNone(s2.safety_intent)
        self.assertEqual(s2.support.get("aabb_support"), {"pos": [-46, 63, 102], "name": "dirt"})

    def test_positive_velocity_off_ground_under_void_guard_skips_block_query(self) -> None:
        c, s, _, mon = self._new_monitor()
        s.set_risk_context(void_guard=True)
        self._tick(c, s, mon, pos=[0.5, 64.2, 0.5], on_ground=False, velocity=[0.0, 0.42, 0.0])
        self.assertEqual(c.block_calls, [])
        self.assertEqual(c.stops, 0)
        self.assertIsNone(s.safety_intent)

    def test_missing_or_malformed_velocity_falls_back_to_prev_y_deltas(self) -> None:
        bad_velocities: list[Any] = [
            "ABSENT",
            None,
            [0.0, float("nan"), 0.0],
            [0.0, float("inf"), 0.0],
            [0.0, float("-inf"), 0.0],
            [0.0, -2.0],
            [0.0, True, 0.0],
            "invalid",
        ]
        for bad_vel in bad_velocities:
            with self.subTest(velocity=bad_vel):
                # 1) void_guard=True 起跳上升：y - prev_y > 0.05 -> 跳过 get_block
                c_up, s_up, _, mon_up = self._new_monitor()
                s_up.set_risk_context(void_guard=True)
                c_up.blocks[(0, 63, 0)] = "stone"
                if bad_vel != "ABSENT":
                    c_up.st["velocity"] = bad_vel
                self._tick(c_up, s_up, mon_up, pos=[0.5, 64.0, 0.5], on_ground=True)
                c_up.block_calls.clear()
                self._tick(c_up, s_up, mon_up, pos=[0.5, 64.5, 0.5], on_ground=False)
                self.assertEqual(c_up.block_calls, [])
                self.assertEqual(c_up.stops, 0)

                # 2) 普通地形下落：首帧 prev_y is None 不误报；次帧 prev_y - y >= void_fall_delta 才报 void_risk
                c_down, s_down, _, mon_down = self._new_monitor()
                if bad_vel != "ABSENT":
                    c_down.st["velocity"] = bad_vel
                self._tick(c_down, s_down, mon_down, pos=[0.5, 65.0, 0.5], on_ground=False)
                self.assertEqual(c_down.stops, 0)
                self._tick(c_down, s_down, mon_down, pos=[0.5, 64.0, 0.5], on_ground=False)
                self.assertEqual(c_down.stops, 1)
                self.assertEqual(s_down.safety_intent["kind"], "void_risk")

    def test_patch_action_clears_speed_and_velocity_except_place(self) -> None:
        s = State()
        s.set_status({
            "pos": [0, 64, 0],
            "health": 20,
            "speed": 1.25,
            "velocity": [0.1, -0.3, 0.0],
        })
        before_at = s.status_at

        s.patch_action({"pos": [2, 64, 0]}, action="place")
        self.assertEqual(s.pos, [0, 64, 0])
        self.assertEqual(s.st["speed"], 1.25)
        self.assertEqual(s.st["velocity"], [0.1, -0.3, 0.0])
        self.assertEqual(s.status_at, before_at)

        s.patch_action({"pos": [2, 64, 0]})
        self.assertEqual(s.pos, [2, 64, 0])
        self.assertNotIn("speed", s.st)
        self.assertNotIn("velocity", s.st)
        self.assertEqual(s.status_at, before_at)


class ExecutorStopTests(unittest.TestCase):
    def test_stop_unreleased_raises_busy_and_blocks_emergency_escape(self) -> None:
        c = _MonitorFakeClient()
        c.stop_result = {"stopped": True, "released": False, "wait_ms": 5000}
        logs: list[str] = []
        ex = Executor(c, State(), log=logs.append)

        with self.assertRaises(ApiError) as ctx:
            ex.stop(raise_on_error=True)
        self.assertEqual(ctx.exception.code, "busy")
        self.assertEqual(ctx.exception.message, "/stop 等待后动作仍未退出")
        self.assertEqual(ctx.exception.extra.get("wait_ms"), 5000)

        escape_fn = Mock(return_value="escaped")
        with self.assertRaises(ApiError) as em_ctx:
            ex.emergency("escape", escape_fn)
        self.assertEqual(em_ctx.exception.code, "busy")
        self.assertEqual(em_ctx.exception.message, "/stop 等待后动作仍未退出")
        escape_fn.assert_not_called()

        logs.clear()
        ex.stop()
        self.assertTrue(any("失败" in line for line in logs))

    def test_stop_released_legacy_and_none_allow_emergency_escape(self) -> None:
        for resp in ({"stopped": True, "released": True}, {"stopped": True}, None):
            with self.subTest(stop_result=resp):
                c = _MonitorFakeClient()
                c.stop_result = resp
                ex = Executor(c, State(), log=lambda *_: None)
                ex.stop(raise_on_error=True)
                res = ex.emergency("escape", lambda _: "escaped")
                self.assertEqual(res, "escaped")
                self.assertEqual(c.stops, 2)


class LastHurtSourceTests(unittest.TestCase):
    def _consume(self, s: State, events: list[dict[str, Any]]) -> None:
        c = _MonitorFakeClient()
        c.evs = list(events)
        s.drain(c)

    def test_returns_latest_hurt_source_and_resets_on_spawn_or_death(self) -> None:
        s = State()
        self.assertIsNone(s.last_hurt_source())

        self._consume(s, [
            {"seq": 1, "type": "hurt", "source": "fall"},
            {"seq": 2, "type": "hurt", "source": "drown"},
            {"seq": 3, "type": "chat", "text": "hi"},
        ])
        self.assertEqual(s.last_hurt_source(), "drown")

        self._consume(s, [{"seq": 4, "type": "hurt", "source": "in_fire"}])
        self.assertEqual(s.last_hurt_source(), "in_fire")

        for reset_type in ("spawn", "death"):
            with self.subTest(reset_type=reset_type):
                st = State()
                self._consume(st, [
                    {"seq": 1, "type": "hurt", "source": "fall"},
                    {"seq": 2, "type": reset_type},
                ])
                self.assertIsNone(st.last_hurt_source())

    def test_invalid_missing_or_stale_hurt_source_returns_none(self) -> None:
        for hurt_ev in (
            {"seq": 1, "type": "hurt"},
            {"seq": 1, "type": "hurt", "source": None},
            {"seq": 1, "type": "hurt", "source": ""},
            {"seq": 1, "type": "hurt", "source": 123},
        ):
            with self.subTest(hurt_ev=hurt_ev):
                s = State()
                self._consume(s, [hurt_ev])
                self.assertIsNone(s.last_hurt_source())

        # 旧 hurt 有 source，但更新的 hurt 没有 source 时，不能回退返回旧值
        s = State()
        self._consume(s, [
            {"seq": 1, "type": "hurt", "source": "fall"},
            {"seq": 2, "type": "hurt"},
        ])
        self.assertIsNone(s.last_hurt_source())


class DigRecoveryAndNavGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def _base_world(self) -> _DigRecoveryWorld:
        return _DigRecoveryWorld(
            pos=(0.5, 64.0, 0.5),
            blocks={
                (0, 63, 0): "grass_block",
                (1, 63, 0): "grass_block",
                (2, 63, 0): "grass_block",
                (2, 64, 0): "oak_log",
            },
        )

    def test_dig_unconfirmed_shifts_to_safe_footing_and_retries_once(self) -> None:
        world = self._base_world()
        world.dig_errors = [ApiError("dig_unconfirmed", "block still exists")]
        ex, state = world.session()

        steps = drive(nav.dig_with_recovery(ex, state, [2, 64, 0]), ex)
        self.assertEqual(ex.acts, ["dig", "move_to", "dig"])
        self.assertEqual([s["op"] for s in steps], ["dig", "move_to", "dig"])
        self.assertEqual(steps[0]["error_code"], "dig_unconfirmed")
        self.assertEqual(world.move_calls, [{"x": None, "y": None, "z": None, "pos": [1.5, 64.0, 0.5], "rng": 0.35}])
        self.assertNotIn((2, 64, 0), world.blocks)

    def test_second_dig_unconfirmed_raises_replan_without_infinite_retry(self) -> None:
        world = self._base_world()
        world.dig_errors = [
            ApiError("dig_unconfirmed", "first unconfirmed"),
            ApiError("dig_unconfirmed", "second unconfirmed"),
        ]
        ex, state = world.session()

        with self.assertRaises(Replan) as ctx:
            drive(nav.dig_with_recovery(ex, state, [2, 64, 0]), ex)
        self.assertEqual(failure(ctx.exception)[0], "dig_unconfirmed")
        self.assertEqual(ex.acts, ["dig", "move_to", "dig"])

    def test_unsafe_preconditions_raise_dig_unconfirmed_without_move(self) -> None:
        cases = (
            "sneaking",
            "in_water",
            "in_lava",
            "not_on_ground",
            "unsupported_current_footing",
        )
        for case in cases:
            with self.subTest(case=case):
                world = self._base_world()
                world.dig_errors = [ApiError("dig_unconfirmed", "unconfirmed")]
                if case == "sneaking":
                    world.st["sneaking"] = True
                elif case == "in_water":
                    world.st["in_water"] = True
                elif case == "in_lava":
                    world.st["in_lava"] = True
                elif case == "not_on_ground":
                    world.st["on_ground"] = False
                elif case == "unsupported_current_footing":
                    world.blocks.pop((0, 63, 0), None)

                ex, state = world.session()
                with self.assertRaises(Replan) as ctx:
                    drive(nav.dig_with_recovery(ex, state, [2, 64, 0]), ex)
                self.assertEqual(failure(ctx.exception)[0], "dig_unconfirmed")
                self.assertEqual(ex.acts, ["dig"])

    def test_changed_stance_or_target_after_move_never_sends_second_dig(self) -> None:
        for guard_case in ("short_move", "dimension_changed", "target_changed"):
            with self.subTest(guard_case=guard_case):
                world = self._base_world()
                world.dig_errors = [ApiError("dig_unconfirmed", "unconfirmed")]

                def bad_move(pos=None, rng=1, mode=guard_case, w=world):
                    if mode == "short_move":
                        w.st["pos"] = [1.0, 64.0, 0.5]  # 距 [1.5, 64.0, 0.5] 为 0.5 > 0.35
                    elif mode == "dimension_changed":
                        w.st["pos"] = list(pos)
                        w.st["dimension"] = "the_nether"
                    elif mode == "target_changed":
                        w.st["pos"] = list(pos)
                        w.blocks[(2, 64, 0)] = "cobblestone"
                    return {"pos": list(w.st["pos"])}

                world.on_move_to = bad_move
                ex, state = world.session()
                if guard_case == "target_changed":
                    drive(nav.dig_with_recovery(ex, state, [2, 64, 0]), ex)
                    self.assertEqual(world.blocks[(2, 64, 0)], "cobblestone")
                else:
                    with self.assertRaises(Replan) as ctx:
                        drive(nav.dig_with_recovery(ex, state, [2, 64, 0]), ex)
                    self.assertEqual(failure(ctx.exception)[0], "dig_unconfirmed")
                self.assertEqual(ex.acts, ["dig", "move_to"])

    def test_non_dig_unconfirmed_error_propagates_without_shifting(self) -> None:
        world = self._base_world()
        world.dig_errors = [ApiError("protected_region", "spawn protection")]
        ex, state = world.session()

        with self.assertRaises(Replan) as ctx:
            drive(nav.dig_with_recovery(ex, state, [2, 64, 0]), ex)
        self.assertEqual(failure(ctx.exception)[0], "protected_region")
        self.assertEqual(ex.acts, ["dig"])

    def test_gather_wood_and_mine_stone_recover_from_dig_unconfirmed(self) -> None:
        wood_world = self._base_world()
        wood_world.dig_errors = [ApiError("dig_unconfirmed", "retry from closer footing")]
        ex_w, state_w = wood_world.session()
        drive(make("gather_wood", {"count": 1}), ex_w, state_w)
        state_w.refresh_inventory(wood_world)
        self.assertEqual(state_w.count("oak_log"), 1)
        self.assertEqual(ex_w.acts, ["dig", "move_to", "dig"])

        stone_world = _DigRecoveryWorld(
            pos=(0.5, 64.0, 0.5),
            blocks={
                (0, 63, 0): "grass_block",
                (1, 63, 0): "grass_block",
                (2, 63, 0): "grass_block",
                (2, 64, 0): "stone",
            },
            items={"wooden_pickaxe": 1},
        )
        stone_world.st["held"] = {"name": "wooden_pickaxe"}
        stone_world.dig_errors = [ApiError("dig_unconfirmed", "retry from closer footing")]
        ex_s, state_s = stone_world.session()
        drive(make("mine_stone", {"count": 1}), ex_s, state_s)
        state_s.refresh_inventory(stone_world)
        self.assertEqual(state_s.count("cobblestone"), 1)
        self.assertEqual(ex_s.acts, ["dig", "move_to", "dig"])

    def test_nav_constants_and_existing_primitives_regression_guard(self) -> None:
        self.assertEqual(nav.PLACE_REACH, 3.5)
        self.assertEqual(nav.SELF_OVERLAP, 0.81)
        self.assertEqual(nav.PLAYER_HEIGHT, 1.8)

        w_breach = GridWorld(
            blocks={(1, 65, 0): "stone", (1, 64, 0): "stone"},
            items={"wooden_pickaxe": 1, "stone_pickaxe": 1},
        )
        ex_b, st_b = w_breach.session()
        breach_steps = drive(nav.breach_1x2(ex_b, st_b, [[1, 65, 0], [1, 64, 0], [1, 66, 0]]), ex_b)
        self.assertEqual([s["op"] for s in breach_steps], ["equip", "dig", "dig"])

        w_bridge = GridWorld(items={"dirt": 3, "cobblestone": 8})
        ex_br, st_br = w_bridge.session()
        bridge_steps = drive(nav.sneak_bridge(ex_br, st_br, [[x, 63, 0] for x in range(1, 6)]), ex_br)
        self.assertEqual(
            [s["op"] for s in bridge_steps],
            ["posture", "place", "place", "place", "move_to_bridge", "place", "place", "posture"],
        )

        w_step = GridWorld(items={"dirt": 5})
        ex_su, st_su = w_step.session()
        step_steps = drive(nav.step_up_1x2(ex_su, st_su, [[1, 64, 0], [0, 64, 0], [0, 65, 0]], "dirt"), ex_su)
        self.assertEqual([s["op"] for s in step_steps], ["place", "step_up_to", "place", "place"])


class CraftSpaceAndNoWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def test_no_window_with_extra_table_forgets_table_marks_memo_and_invalidates_vc(self) -> None:
        table_pos = [2, 64, 0]
        world = _CraftRecoveryWorld(blocks={(2, 64, 0): "crafting_table"}, items={"oak_planks": 3, "stick": 2})
        world.craft_errors = [ApiError("no_window", "table closed", {"table": table_pos})]
        ex, state = world.session()

        KNOWN_TABLES.append((2.0, 64.0, 0.0))
        memo = memo_for(state)
        memo.record_seen("station", "crafting_table", table_pos, dimension="overworld")
        vc = voxel_cache_for(state)
        vc.ingest_find_blocks({"blocks": [{"name": "crafting_table", "pos": table_pos}]}, dimension="overworld", client=world)

        with self.assertRaises(Replan) as ctx:
            drive(_craft_with_space(ex, state, "wooden_pickaxe"), ex)
        self.assertEqual(failure(ctx.exception)[0], "no_window")
        self.assertFalse(has_known_table(state.pos))
        self.assertTrue(memo.is_blocked(table_pos, dimension="overworld", category="station"))

        # 体素缓存必须已失效：再次查询会穿透到底层 client.get_block
        probe_client = Mock()
        probe_client.get_block = Mock(return_value={"name": "air"})
        probe_client._block_cache_gen = getattr(world, "_block_cache_gen", 0)
        vc.get_block(probe_client, table_pos, dimension="overworld")
        probe_client.get_block.assert_called_once_with(table_pos)

    def test_no_window_without_extra_table_forgets_active_table_in_craft_gear(self) -> None:
        table_pos = [2, 64, 0]
        world = _CraftRecoveryWorld(blocks={(2, 64, 0): "crafting_table"}, items={"oak_planks": 3, "stick": 2})
        world.craft_errors = [ApiError("no_window", "table closed without extra")]
        ex, state = world.session()
        vc = voxel_cache_for(state)
        vc.ingest_find_blocks({"blocks": [{"name": "crafting_table", "pos": table_pos}]}, dimension="overworld", client=world)

        with self.assertRaises(Replan) as ctx:
            drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        self.assertEqual(failure(ctx.exception)[0], "no_window")
        self.assertFalse(has_known_table(state.pos))
        self.assertTrue(memo_for(state).is_blocked(table_pos, dimension="overworld", category="station"))
        self.assertNotIn(("overworld", 2, 64, 0), vc._blocks)

    def test_inventory_full_eats_singleton_unenchanted_food_and_retries_once(self) -> None:
        world = _CraftRecoveryWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"oak_planks": 3, "stick": 2, "bread": 1},
            empty_slots=0,
            food=16,
        )
        world.craft_errors = [ApiError("inventory_full", "backpack full")]
        ex, state = world.session()

        steps = drive(_craft_with_space(ex, state, "wooden_pickaxe", table_pos=[2, 64, 0]), ex)
        self.assertEqual(ex.acts, ["craft", "use_item", "craft"])
        self.assertEqual([s["op"] for s in steps], ["craft", "use_item", "craft"])
        state.refresh_inventory(world)
        self.assertEqual(state.count("wooden_pickaxe"), 1)
        self.assertEqual(state.count("bread"), 0)

    def test_inventory_full_refuses_protected_stacked_or_full_hunger_food(self) -> None:
        refuse_cases = (
            (
                "enchanted_food",
                16,
                [
                    {"name": "oak_planks", "count": 3, "slot": 0},
                    {"name": "stick", "count": 2, "slot": 1},
                    {"name": "bread", "count": 1, "slot": 2, "enchantments": [{"id": "unbreaking", "lvl": 1}]},
                ],
                1,
            ),
            (
                "custom_named_food",
                16,
                [
                    {"name": "oak_planks", "count": 3, "slot": 0},
                    {"name": "stick", "count": 2, "slot": 1},
                    {"name": "bread", "count": 1, "slot": 2, "custom_name": "Lucky Bread"},
                ],
                1,
            ),
            (
                "stacked_food",
                16,
                [
                    {"name": "oak_planks", "count": 3, "slot": 0},
                    {"name": "stick", "count": 2, "slot": 1},
                    {"name": "bread", "count": 2, "slot": 2},
                ],
                2,
            ),
            (
                "two_separate_stacks_same_food",
                16,
                [
                    {"name": "oak_planks", "count": 3, "slot": 0},
                    {"name": "stick", "count": 2, "slot": 1},
                    {"name": "bread", "count": 1, "slot": 2},
                    {"name": "bread", "count": 1, "slot": 3},
                ],
                2,
            ),
            (
                "full_hunger",
                20,
                [
                    {"name": "oak_planks", "count": 3, "slot": 0},
                    {"name": "stick", "count": 2, "slot": 1},
                    {"name": "bread", "count": 1, "slot": 2},
                ],
                1,
            ),
        )
        for label, food_val, entries, expected_bread in refuse_cases:
            with self.subTest(case=label):
                world = _CraftRecoveryWorld(
                    blocks={(2, 64, 0): "crafting_table"},
                    inv_entries=entries,
                    empty_slots=0,
                    food=food_val,
                )
                world.craft_errors = [ApiError("inventory_full", "backpack full")]
                ex, state = world.session()

                with self.assertRaises(Replan) as ctx:
                    drive(_craft_with_space(ex, state, "wooden_pickaxe"), ex)
                self.assertEqual(failure(ctx.exception)[0], "inventory_full")
                self.assertEqual(ex.acts, ["craft"])
                state.refresh_inventory(world)
                self.assertEqual(state.count("bread"), expected_bread)

    def test_inventory_full_retry_failure_raises_replan_without_looping(self) -> None:
        world = _CraftRecoveryWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"oak_planks": 3, "stick": 2, "bread": 1},
            empty_slots=0,
            food=16,
        )
        world.craft_errors = [
            ApiError("inventory_full", "first full"),
            ApiError("inventory_full", "still full"),
        ]
        ex, state = world.session()

        with self.assertRaises(Replan) as ctx:
            drive(_craft_with_space(ex, state, "wooden_pickaxe"), ex)
        self.assertEqual(failure(ctx.exception)[0], "inventory_full")
        self.assertEqual(ex.acts, ["craft", "use_item", "craft"])

    def test_inventory_full_with_positive_gained_returns_without_eating(self) -> None:
        world = _CraftRecoveryWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"oak_planks": 3, "stick": 2, "bread": 1},
            empty_slots=0,
            food=16,
        )
        world.craft_errors = [ApiError("inventory_full", "partial output", {"gained": 1})]
        ex, state = world.session()

        steps = drive(_craft_with_space(ex, state, "wooden_pickaxe"), ex)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual([s["op"] for s in steps], ["craft"])
        state.refresh_inventory(world)
        self.assertEqual(state.count("bread"), 1)

    def test_full_pack_clears_slot_before_first_pickaxe_request(self) -> None:
        for item, material, discard, generic in (
            ("stone_pickaxe", "cobblestone", "birch_leaves", False),
            ("iron_pickaxe", "iron_ingot", "mangrove_leaves", False),
            ("diamond_pickaxe", "diamond", "pale_oak_leaves", True),
        ):
            with self.subTest(item=item):
                world = _SlottedCraftWorld({material: 12, "stick": 8, discard: 17}, debit_when_full=True)
                ex, state = world.session()
                if generic:
                    flow = craft_recipe(ex, state, item, table_pos=[2, 64, 0])
                else:
                    flow = _craft_with_space(ex, state, item, table_pos=[2, 64, 0])
                steps = drive(flow, ex)

                self.assertEqual([step["op"] for step in steps], ["drop", "craft"])
                self.assertEqual(world.calls, [("drop", {"item": discard, "count": 17}),
                                               ("craft", {"item": item, "count": 1})])
                self.assertEqual((state.count(item), state.count(material), state.count("stick")), (1, 9, 6))

    def test_full_pack_only_clears_when_the_whole_stick_batch_needs_it(self) -> None:
        for planks, sticks, actions in (
            (4, 0, ["drop", "craft"]),
            (4, 63, ["drop", "craft"]),
            (4, 60, ["craft"]),
            (2, 0, ["craft"]),
        ):
            with self.subTest(planks=planks, sticks=sticks):
                items = {"oak_planks": planks, "birch_leaves": 16}
                if sticks:
                    items["stick"] = sticks
                world = _SlottedCraftWorld(items, debit_when_full=True)
                ex, state = world.session()
                drive(make("craft_gear", {"item": "stick"}), ex, state)
                self.assertEqual(ex.acts, actions)
                self.assertEqual(state.count("stick"), sticks + 4)
                self.assertEqual(state.count("oak_planks"), planks - 2)
                self.assertEqual(state.count("birch_leaves"), 0 if "drop" in actions else 16)

    def test_full_pack_without_safe_discard_never_spends_diamonds(self) -> None:
        world = _SlottedCraftWorld({"diamond": 12, "stick": 8}, debit_when_full=True)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "背包已满"):
            drive(craft_recipe(ex, state, "diamond_pickaxe", table_pos=[2, 64, 0]), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual((state.count("diamond"), state.count("stick")), (12, 8))

    @patch("mcagent.loop.starter_skills.time.sleep")
    def test_silent_full_craft_drops_one_low_value_stack_before_retry(self, _sleep) -> None:
        for item, table, gained in (
            ("stone_pickaxe", [2, 64, 0], 1),
            ("crafting_table", None, 1),
            ("oak_planks", None, 4),
        ):
            with self.subTest(item=item):
                world = _SlottedCraftWorld({
                    "cobblestone": 10 * 64, "stick": 2, "oak_log": 3, "crafting_table": 1,
                    "oak_planks": 12, "leaf_litter": 37, "dirt": 134,
                })
                ex, state = world.session()
                before = state.count(item)
                steps = drive(_craft_with_space(ex, state, item, table_pos=table, empty_retries=0), ex)

                self.assertEqual([s["op"] for s in steps], ["craft", "drop", "craft"])
                self.assertEqual([args for op, args in world.calls if op == "drop"],
                                 [{"item": "leaf_litter", "count": 37}])
                self.assertEqual(state.count(item), before + gained)
                self.assertEqual(state.count("dirt"), 134)
                self.assertEqual(state.count("cobblestone"), 10 * 64 - (3 if table else 0))

    def test_full_craft_prefers_single_food_before_first_request(self) -> None:
        world = _SlottedCraftWorld({"oak_planks": 8, "leaf_litter": 14, "bread": 1}, food=16)
        ex, state = world.session()
        drive(_craft_with_space(ex, state, "crafting_table"), ex)
        self.assertEqual(ex.acts, ["use_item", "craft"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("leaf_litter"), 14)

    def test_full_table_craft_can_release_unreserved_masonry_with_bridge_stock_intact(self) -> None:
        world = _SlottedCraftWorld({
            "oak_planks": 5, "oak_log": 5, "dirt": 16, "cobblestone": 64,
            "raw_copper": 16, "gravel": 3, "stone_bricks": 3, "diamond": 2,
        }, food=15, debit_when_full=True)
        ex, state = world.session()

        drive(make("craft_gear", {"item": "crafting_table"}), ex, state)

        self.assertEqual(world.calls, [("drop", {"item": "stone_bricks", "count": 3}),
                                      ("craft", {"item": "crafting_table", "count": 1})])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertEqual(state.count("oak_planks"), 1)
        self.assertEqual(state.count("oak_log"), 5)
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(state.count("diamond"), 2)

    def test_full_travel_table_releases_only_unreserved_masonry(self) -> None:
        for cobble, reserve in ((64, 1), (63, 0)):
            with self.subTest(cobble=cobble, reserve=reserve):
                world = _SlottedCraftWorld({"oak_planks": 5, "stone_bricks": 3, "cobblestone": cobble})
                ex, state = world.session()
                if reserve:
                    book = ReservationBook()
                    self.assertTrue(book.reserve(state, "build", "stone_bricks", reserve))
                    bind_reservation_book(state, book)
                    with self.assertRaises(EnvBlocked):
                        drive(make("craft_gear", {"item": "crafting_table"}), ex, state)
                    self.assertEqual(ex.acts, [])
                    self.assertEqual(state.count("stone_bricks"), 3)
                else:
                    drive(make("craft_gear", {"item": "crafting_table"}), ex, state)
                    self.assertEqual(ex.acts, ["drop", "craft"])
                    self.assertEqual(state.count("stone_bricks"), 0)
                    self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("cobblestone"), cobble)

    def test_full_travel_table_does_not_keep_replacing_the_diamond_plan(self) -> None:
        world = _SlottedCraftWorld({"oak_planks": 5, "oak_log": 5, "diamond_pickaxe": 1, "bread": 4})
        world.st.update(is_day=True, time_of_day=4000)
        ex, state = world.session()
        planner = CampaignPlanner(mode="campaign", min_verified="offline", mine_surface_observer=lambda _: True)
        mine = PlanDecision(make("mine_diamond", {}), "rule", "开始采钻")

        with patch.object(planner, "_select_skill", return_value=mine):
            prep = planner.select(state, []).skill
            self.assertEqual(prep.goal, "craft:crafting_table")
            with self.assertRaises(EnvBlocked) as caught:
                drive(prep, ex, state)
            planner.record_environment_block(prep, caught.exception, state)
            self.assertEqual(ex.acts, [])
            self.assertEqual(state.count("oak_planks"), 5)

            planner.rules.refresh_environment_blocks(state)
            self.assertIs(planner.select(state, []).skill, mine.skill)

            del world.items["bread"]
            state.invalidate_inventory()
            state.refresh_inventory(world)
            planner.rules.refresh_environment_blocks(state)
            prep = planner.select(state, []).skill
            self.assertEqual(prep.goal, "craft:crafting_table")
            drive(prep, ex, state)
            self.assertEqual(ex.acts, ["craft"])
            self.assertEqual(state.count("crafting_table"), 1)

    def test_full_craft_does_not_submit_without_confirmed_slot(self) -> None:
        world = _SlottedCraftWorld({"oak_planks": 8, "leaf_litter": 14, "diorite": 64})
        ex, state = world.session()
        with patch.object(world, "drop", return_value={"inventory": {}}):
            with self.assertRaisesRegex(Replan, "背包已满"):
                drive(_craft_with_space(ex, state, "crafting_table"), ex)
        self.assertEqual(ex.acts, ["drop"])
        self.assertEqual(state.count("crafting_table"), 0)
        self.assertEqual(state.count("oak_planks"), 8)

    def test_full_craft_drops_only_surplus_building_materials(self) -> None:
        for name, stock, dropped in (
            ("dirt", 134, 64), ("dirt", 64, 0),
            ("cobblestone", 5 * 64, 64), ("cobblestone", 4 * 64, 64),
            ("cobblestone", 2 * 64, 64), ("cobblestone", 64, 0),
            ("mud", 128, 64), ("mud", 64, 0),
            ("sand", 128, 64), ("sand", 64, 0),
        ):
            with self.subTest(name=name, stock=stock):
                world = _SlottedCraftWorld({"oak_planks": 8, name: stock})
                ex, state = world.session()
                if dropped:
                    drive(_craft_with_space(ex, state, "crafting_table"), ex)
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertEqual(ex.acts, ["drop", "craft"])
                else:
                    with self.assertRaisesRegex(Replan, "背包已满"):
                        drive(_craft_with_space(ex, state, "crafting_table"), ex)
                    self.assertEqual(ex.acts, [])
                self.assertEqual(state.count(name), stock - dropped)

    @patch("mcagent.loop.starter_skills.time.sleep")
    def test_silent_full_craft_retries_only_once_after_clearing_slot(self, _sleep) -> None:
        world = _SlottedCraftWorld({"oak_planks": 8, "crafting_table": 1, "leaf_litter": 14, "diorite": 64})
        ex, state = world.session()
        with patch.object(world, "craft", return_value={"crafted": "crafting_table", "gained": 0}):
            with self.assertRaisesRegex(Replan, "gained=0"):
                drive(_craft_with_space(ex, state, "crafting_table"), ex)
        self.assertEqual(ex.acts, ["craft", "drop", "craft"])
        self.assertEqual(state.count("diorite"), 64)

    @patch("mcagent.loop.starter_skills.time.sleep")
    def test_silent_full_craft_does_not_retry_after_full_recipe_debit(self, _sleep) -> None:
        world = _SlottedCraftWorld({"oak_planks": 8, "crafting_table": 1, "leaf_litter": 14})
        ex, state = world.session()

        def debit_without_output(item, count=1, *, stop_on=None):
            world.items["oak_planks"] -= 4
            return {"crafted": item, "gained": 0}

        with patch.object(world, "craft", side_effect=debit_without_output):
            with self.assertRaisesRegex(Replan, "gained=0"):
                drive(_craft_with_space(ex, state, "crafting_table"), ex)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("oak_planks"), 4)
        self.assertEqual(state.count("leaf_litter"), 14)


if __name__ == "__main__":
    unittest.main()
