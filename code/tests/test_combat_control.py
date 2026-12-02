"""Scripted pursuit receipts; blocks from GridWorld, no simulated physics."""
import math
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.combat_control import control_chase_and_strike
from mcagent.skills.encounter import combat_melee
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive

TARGET = 71


class PursuitWorld(ScriptedWorld):
    def __init__(self, x, *, y=64, name="sheep", kind="animal", **kwargs):
        super().__init__(blocks={(x, 63, z): "grass_block" for x in range(-4, 40) for z in range(-4, 8)}, **kwargs)
        self.st.update(dimension="overworld", is_day=True, velocity=[0, 0, 0])
        self.entities = {TARGET: dict(id=TARGET, name=name, type=kind, pos=[x, y, 0.5], health=8)}

    def get_entities(self, radius=32, types=None):
        return {"entities": [dict(e, pos=list(e["pos"])) for e in self.entities.values()
                             if (not types or e["name"] in types or e["type"] in types)
                             and math.dist(e["pos"], self.st["pos"]) <= radius]}

    def find_blocks(self, **kwargs):
        return {"blocks": []}

    def attack(self, entity_id, timeout_ms=20000, **kwargs):
        return self._reply("attack", dict(entity_id=entity_id, timeout_ms=timeout_ms, **kwargs))

    def place_player(self, x, y=64, z=0.5):
        self.st["pos"] = [x, y, z]
        return {"pos": self.st["pos"], "on_ground": self.st["on_ground"]}


def swing(eid=TARGET, interval=625):
    return {"hits": [{"entity": None if eid is None else {"id": eid}}], "hit_interval_ms": interval}


def run(flow, ex):
    def capture():
        result.append((yield from flow))

    result = []
    steps = drive(capture(), ex)
    return result[0], steps


class PursuitTests(unittest.TestCase):
    def kill(self, world, **request):
        self.assertIs(type(request["hit"]), int)
        self.assertEqual(request["hit"], 1)
        self.assertEqual(request["stop_on"], ("death",))
        self.assertFalse(any(request.get(k) for k in ("jump", "sprint", "forward", "back")))
        del world.entities[TARGET]
        return swing()

    def test_distant_snapshot_then_reaims_for_moving_prey(self):
        w = PursuitWorld(12.5)
        ex, state = w.session()

        def approach(w, pos, entity_id, **_):
            self.assertEqual((pos, entity_id), ([12.5, 64, 0.5], None))
            w.entities[TARGET]["pos"] = [10.5, 64, 4.5]
            return w.place_player(10.5)

        def chase(w, **request):
            self.assertTrue(request["forward"] and request["sprint"])
            self.assertIn(request["ms"], range(250, 351))
            self.assertAlmostEqual(abs(request["yaw"]), math.pi)
            w.entities[TARGET]["pos"] = [12.5, 64, 2.5]
            return w.place_player(10.5, z=2.5)

        def hit(w, **request):
            self.assertAlmostEqual(request["yaw"], -math.pi / 2)
            return self.kill(w, **request)

        w.queue("move_to", approach)
        w.queue("control", chase, hit)
        result, steps = run(control_chase_and_strike(ex, state, TARGET), ex)
        self.assertTrue(result.killed)
        self.assertEqual([s["op"] for s in steps], ["move_to", "control", "control"])

    def test_single_block_step_sprint_jumps(self):
        w = PursuitWorld(5.5, y=65)
        w.blocks.update({(x, 64, 0): "stone" for x in range(1, 6)})
        ex, state = w.session()

        def climb(w, **request):
            self.assertTrue(request["forward"] and request["sprint"] and request["jump"])
            self.assertNotIn("hit", request)
            return w.place_player(3.5, y=65)

        w.queue("control", climb, self.kill)
        result, _ = run(control_chase_and_strike(ex, state, TARGET), ex)
        self.assertTrue(result.killed)

    def test_hazards_and_unknown_columns_do_not_send_controls(self):
        for blocks in ({(1, 63, 0): "air", (1, 60, 0): "stone"}, {(1, 64, 0): "lava"},
                       {(1, 63, 0): "air", (1, 62, 0): "lava"}, {(1, 64, 0): "cactus"},
                       {(1, 65, 0): "stone"}, {(1, 63, 0): ""}):
            with self.subTest(blocks=blocks):
                w = PursuitWorld(4.5)
                w.blocks.update(blocks)
                ex, state = w.session()
                result, _ = run(control_chase_and_strike(ex, state, TARGET), ex)
                self.assertEqual(result.reason, "blocked")
                self.assertEqual(ex.acts, [])

    def test_critical_swing_waits_for_observed_descent(self):
        w = PursuitWorld(2, name="zombie", kind="hostile")
        ex, state = w.session()

        def jump(w, **request):
            self.assertTrue(request["jump"])
            self.assertFalse(request.get("hit") or request.get("sprint"))
            w.st.update(on_ground=False, velocity=[0, 2, 0])
            return w.place_player(0.5, y=65.1)

        def hit(w, **request):
            self.assertLess(w.st["velocity"][1], 0)
            self.assertGreater(w.st["pos"][1], 64)
            return self.kill(w, **request)

        def frame(_):
            if TARGET not in w.entities:
                w.place_player(0.5)
                w.st.update(on_ground=True, velocity=[0, 0, 0])
            else:
                w.st["velocity"] = [0, -1, 0]

        w.queue("control", jump, hit)
        with patch("mcagent.skills.combat_control.time.sleep", side_effect=frame):
            result, _ = run(control_chase_and_strike(ex, state, TARGET, allow_crit=True), ex)
        self.assertTrue(result.killed)
        self.assertTrue(state.st["on_ground"])

    def test_cooldown_then_wrong_entity_does_not_confirm_kill(self):
        w = PursuitWorld(2)
        ex, state = w.session()
        clock = [100.0]

        def misdirected(w, **_):
            self.assertGreaterEqual(clock[0], 101.25)
            del w.entities[TARGET]
            return swing(72)

        w.queue("control", swing(interval=1250), misdirected)
        with patch.multiple("mcagent.skills.combat_control.time", monotonic=lambda: clock[0],
                            sleep=lambda s: clock.__setitem__(0, clock[0] + s)):
            result, _ = run(control_chase_and_strike(ex, state, TARGET), ex)
        self.assertEqual(result.reason, "intercepted")
        self.assertEqual(ex.acts, ["control", "control"])

    def test_food_control_moves_before_striking_prey_at_1_9(self):
        w = PursuitWorld(2.4, name="cow")
        ex, state = w.session()

        def approach(w, **request):
            self.assertTrue(request.get("forward"))
            self.assertNotIn("hit", request)
            return w.place_player(1.4)

        w.queue("control", approach, self.kill)
        result, steps = run(
            make("gather_food", {"cook": False})._hunt_single_animal(ex, state, TARGET, 0, monotonic() + 5), ex,
        )
        self.assertEqual([s["reason"] for s in steps if s["op"] == "control"], ["combat_chase", "combat_strike"])
        self.assertEqual(result, (True, 0))
        w.assert_exhausted()

    def test_food_control_zero_hit_bursts_stop_hunt_before_third_prey(self):
        w = PursuitWorld(1.0, name="cow")
        for eid, x in ((72, 1.5), (73, 2.0)):
            w.entities[eid] = dict(w.entities[TARGET], id=eid, pos=[x, 64, 0.5])
        w.queue("control", *(swing(None) for _ in range(4)))
        ex, state = w.session()

        with patch("mcagent.skills.combat_control.swing_cooldown_s", return_value=0):
            with self.assertRaisesRegex(EnvBlocked, "连续两次追击失败"):
                drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        w.assert_exhausted()

    def test_food_rescans_after_pickup_timeout_and_far_hop_landing(self):
        for pickup_distance in (3, 14):
            with self.subTest(pickup_distance=pickup_distance):
                # Starts <=10m, but while waiting for the first landing it can run beyond 10m.
                w = PursuitWorld(8.5, items={"stone_sword": 1})
                w.entities[72] = dict(id=72, name="item", type="item", pos=[1.5, 64, 0.5], item="beefx1")
                ex, state = w.session()
                skill = make("gather_food", {"target_restore": 4, "cook": False})
                self.assertEqual(w.st["food"], 20)
                self.assertTrue(skill.can_start(state))

                def pickup_timeout(w, pos, entity_id, **_):
                    self.assertEqual((pos, entity_id), ([1.5, 64, 0.5], None))
                    w.place_player(1.5, 64.3)
                    w.st["on_ground"] = False
                    del w.entities[72]  # The pickup yields no inventory gain.
                    raise ApiError("timeout", "pickup displaced player but did not land")

                def chase_timeout(w, pos, entity_id, **_):
                    self.assertEqual((pos, entity_id), ([15.5, 64, 0.5], None))
                    self.assertTrue(w.st["on_ground"])
                    w.place_player(13.5, 64.3)
                    w.st["on_ground"] = False
                    raise ApiError("timeout", "chase displaced player but did not land")

                def land(_):
                    x = w.st["pos"][0]
                    w.place_player(x)
                    w.st["on_ground"] = True
                    w.entities[TARGET]["pos"] = [x + (pickup_distance if x == 1.5 else 2), 64, 0.5]

                def chase(w, **request):
                    self.assertTrue(w.st["on_ground"] and request["forward"])
                    return w.place_player(w.entities[TARGET]["pos"][0] - 1)

                def hit(w, **request):
                    self.assertTrue(w.st["on_ground"])
                    pos = w.entities[TARGET]["pos"]
                    w.entities[73] = dict(id=73, name="item", type="item", pos=pos, item="muttonx2")
                    return self.kill(w, **request)

                def collect(w, pos, entity_id, **_):
                    self.assertEqual((pos, entity_id), (w.entities[73]["pos"], None))
                    del w.entities[73]
                    w.items["mutton"] = 2
                    return w.place_player(*pos)

                far = pickup_distance > 10
                w.queue("move_to", pickup_timeout, *([chase_timeout] if far else []), collect)
                w.queue("control", chase, hit)
                with patch("mcagent.skills.survival_food.time.sleep", side_effect=land):
                    steps = drive(skill, ex, state)
                self.assertEqual(state.count("mutton"), 2)
                self.assertEqual([s["reason"] for s in steps if s["op"] == "food_hunt_control"], ["enter", "dead"])
                self.assertEqual([s["gained"] for s in steps if s["op"] == "food_hunt_pickup"], [{"mutton": 2}])
                w.assert_exhausted()

    def test_landing_budget_expires_into_original_low_displacement_breaker(self):
        for budget in (0.08, 1.0):
            with self.subTest(budget=budget):
                w = PursuitWorld(12.5)
                w.st["on_ground"] = False
                ex, state = w.session()
                skill = make("gather_food", {"cook": False})
                clock = [10.0]
                with patch("mcagent.skills.survival_food.monotonic", side_effect=lambda: clock[0]), \
                        patch("mcagent.skills.survival_food.time.sleep", side_effect=lambda d: clock.__setitem__(0, clock[0] + d)):
                    result, _ = run(skill._hunt_single_animal(ex, state, TARGET, 1, 10 + budget), ex)
                self.assertEqual(result, (False, 2))
                self.assertAlmostEqual(clock[0] - 10, min(budget, 0.5))
                self.assertEqual(ex.acts, [])

    def test_danger_during_settle_cancels_before_any_chase(self):
        for status in ({"in_water": True}, {"health": 17}, {"ready": False}, {"last_death": {"t": 1}},
                       {"dimension": "the_nether"}, {"nearest_hostile": {"dist": 4}}, {"preempt": True}):
            with self.subTest(status=status):
                w = PursuitWorld(12.5)
                w.st["on_ground"] = False
                ex, state = w.session()
                skill = make("gather_food", {"cook": False})

                def danger(_):
                    w.st.update(on_ground=True, **status)
                    if status.get("preempt"):
                        ex.emergency("test preemption")

                with patch("mcagent.skills.survival_food.time.sleep", side_effect=danger) as sleep:
                    with self.assertRaises(Replan):
                        drive(skill._hunt_single_animal(ex, state, TARGET, 0, monotonic() + 5), ex)
                sleep.assert_called_once()
                self.assertEqual(ex.acts, [])

    def test_unarmed_emergency_gate_and_legacy_standing_attack(self):
        w = PursuitWorld(2)
        ex, state = w.session()
        skill = make("gather_food", {"target_restore": 4, "cook": False})
        self.assertTrue(skill.blocked(state))
        w.st["food"] = 16
        state.set_status(w.status())
        self.assertEqual(skill.blocked(state), "")

        def standing_attack(w, entity_id, chase, **_):
            self.assertEqual((entity_id, chase), (TARGET, False))
            del w.entities[TARGET]
            w.items["mutton"] = 2
            return {"killed": True, "hits": 1}

        w.queue("control", ApiError("unsupported_api", "legacy gateway"))
        w.queue("attack", standing_attack)
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["control", "attack"])
        self.assertEqual(state.count("mutton"), 2)

    def test_direct_unsupported_falls_back_but_stop_does_not(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                w = PursuitWorld(2, name="zombie", kind="hostile")
                w.blocks[0, 66, 0] = "stone"  # No jump clearance.
                ex, state = w.session()
                w.queue("control", {"interrupted_by": "stop"} if interrupted else ApiError("unsupported_api", "no route"))
                flow = combat_melee(ex, state, w.entities[TARGET], retreat_pos=(-1.5, 64, 0.5), tactic="direct")
                if interrupted:
                    with self.assertRaisesRegex(Replan, "interrupted_by=stop"):
                        drive(flow, ex)
                    self.assertEqual(ex.acts, ["control"])
                else:
                    def legacy(w, entity_id, **_):
                        self.assertEqual(entity_id, TARGET)
                        del w.entities[TARGET]
                        return {"killed": True, "hits": 1}

                    w.queue("attack", legacy)
                    result, _ = run(flow, ex)
                    self.assertTrue(result["confirmed"])
                    self.assertEqual(ex.acts, ["control", "attack"])

    def test_kite_preserves_backstep_between_control_swings(self):
        w = PursuitWorld(2, name="creeper", kind="hostile")
        ex, state = w.session()

        def backstep(w, **request):
            self.assertTrue(request["back"])
            self.assertEqual(request["ms"], 450)
            return w.place_player(-0.5)

        w.queue("control", swing(), backstep, self.kill)
        w.queue("look", {"yaw": -math.pi / 2})
        with patch("mcagent.skills.encounter.wait_attack_cooldown"):
            result, steps = run(combat_melee(ex, state, w.entities[TARGET], retreat_pos=(-1.5, 64, 0.5), tactic="kite"), ex)
        self.assertTrue(result["confirmed"])
        self.assertEqual([s.get("tactic", s.get("reason")) for s in steps],
                         ["combat_strike", "kite_backstep", "combat_strike"])
