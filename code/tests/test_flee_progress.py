"""Short-range flee confirms observed retreat, not the last action's displacement."""
import math
import unittest
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.runtime import Replan
from mcagent.skills.escape import _flee_hostile
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class PursuitWorld(GridWorld):
    def __init__(self, name, initial_dist, *, sprint_moved, sprint_dist, timeout_dist=None, health=20):
        super().__init__(blocks={(x, 63, z): "stone" for x in range(-20, 21) for z in range(-8, 9)})
        self.st["health"] = health
        self.name = name
        self.sprint_moved = sprint_moved
        self.sprint_dist = sprint_dist
        self.timeout_dist = timeout_dist
        self.sprinted = False
        self.observe_hostile(initial_dist)

    def observe_hostile(self, dist):
        x, y, z = self.st["pos"]
        self.st["nearest_hostile"] = {"id": 7, "name": self.name, "dist": dist, "pos": [x - dist, y, z]}

    def control(self, **keys):
        self.calls.append(("control", keys))
        if not self.sprinted:
            self.st["pos"][0] += self.sprint_moved
            self.observe_hostile(self.sprint_dist)
            self.sprinted = True
            return {"pos": self.st["pos"][:], "moved": self.sprint_moved}
        return {"pos": self.st["pos"][:], "moved": 0}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        self.calls.append(("move_to", {"stop_on": stop_on}))
        if self.timeout_dist is not None:
            self.observe_hostile(self.timeout_dist)
        raise ReadTimeout("no further displacement during pathfinding")


class FleeProgressTests(unittest.TestCase):
    def test_no_hostile_flee_requires_observed_horizontal_relocation(self):
        for outcome in ("stationary", "vertical_only", "moved"):
            with self.subTest(outcome=outcome):
                world = GridWorld(blocks={(x, 63, z): "stone" for x in range(-3, 4) for z in range(-3, 4)})
                ex, state = world.session()
                move_to = world.move_to

                def move(*args, **kwargs):
                    if outcome == "moved":
                        return move_to(*args, **kwargs)
                    if outcome == "vertical_only":
                        world.st["pos"] = [0.5, 67.0, 0.5]
                    return {"pos": list(kwargs["pos"])}  # Acknowledged, but /status disagrees.

                skill = EmergencyEscape(intent="flee")
                with patch.object(world, "move_to", side_effect=move):
                    if outcome == "moved":
                        drive(skill, ex, state)
                        self.assertGreaterEqual(math.hypot(state.pos[0] - 0.5, state.pos[2] - 0.5), 2.0)
                    else:
                        with self.assertRaisesRegex(Replan, "水平位移不足"):
                            drive(skill, ex, state)
                self.assertEqual(ex.acts.count("move_to"), 1)

    def test_no_hostile_flee_does_not_walk_off_only_observed_support(self):
        world = GridWorld(blocks={(0, 63, 0): "stone"})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "水平位移不足"):
            drive(EmergencyEscape(intent="flee"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_void_risk_flee_completes_after_one_block_landing(self):
        for fall_intent in (None, {"kind": "void_risk"}):
            with self.subTest(fall_intent=fall_intent):
                world = GridWorld(blocks={(1, 63, 0): "stone"})
                world.st["on_ground"] = False
                ex, state = world.session()
                state.set_safety_intent(fall_intent)
                move_to = world.move_to

                def land(*args, **kwargs):
                    result = move_to(*args, **kwargs)
                    world.st["on_ground"] = True
                    state.set_safety_intent(None)
                    return result

                skill = EmergencyEscape(intent="flee")
                with patch.object(world, "move_to", side_effect=land):
                    drive(skill, ex, state)
                self.assertEqual(state.pos, [1.5, 64.0, 0.5])
                self.assertEqual(skill.verify_done(state), "")

    def test_void_risk_flee_already_on_safe_ground_does_not_relocate(self):
        for already_landed in (False, True):
            with self.subTest(already_landed=already_landed):
                world = GridWorld(blocks={(0, 63, 0): "stone", (3, 63, 0): "stone"})
                world.st["on_ground"] = already_landed
                ex, state = world.session()
                state.set_safety_intent({"kind": "void_risk"})
                world.st["on_ground"] = True  # May land before the primitive refreshes /status.
                skill = EmergencyEscape(intent="flee")
                drive(skill, ex, state)
                self.assertEqual(state.pos, [0.5, 64.0, 0.5])
                self.assertEqual(ex.acts, [])
                self.assertEqual(skill.verify_done(state), "")

    def test_void_risk_flee_requires_dry_ground_even_after_move_ack(self):
        for hazard in ("on_ground", "in_water", "submerged", "in_lava", "on_fire"):
            with self.subTest(hazard=hazard):
                world = GridWorld(blocks={(2, 63, 0): "stone"})
                world.st["on_ground"] = False
                ex, state = world.session()
                state.set_safety_intent({"kind": "void_risk"})
                move_to = world.move_to

                def unsafe_move(*args, **kwargs):
                    result = move_to(*args, **kwargs)
                    world.st.update(on_ground=True)
                    world.st[hazard] = hazard != "on_ground"
                    return result

                with patch.object(world, "move_to", side_effect=unsafe_move):
                    with self.assertRaises(Replan):
                        drive(EmergencyEscape(intent="flee"), ex, state)
                self.assertEqual(state.pos, [2.5, 64.0, 0.5])

    def test_void_risk_flee_accepts_observed_support_without_step_success(self):
        for floor in ("stone", "air"):
            with self.subTest(floor=floor):
                world = GridWorld(blocks={(0, 63, 0): floor})
                world.st["on_ground"] = False
                ex, state = world.session()
                state.set_safety_intent({"kind": "void_risk"})

                def settled_without_action(ex, state, intent, **kwargs):
                    world.st["on_ground"] = True
                    state.refresh_status(ex.client, max_age_s=0)
                    yield from ()
                    return False

                skill = EmergencyEscape(intent="flee")
                with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                           return_value=settled_without_action):
                    if floor == "stone":
                        drive(skill, ex, state)
                        self.assertEqual(skill.verify_done(state), "")
                    else:
                        with self.assertRaises(Replan):
                            drive(skill, ex, state)

    def test_close_melee_retreats_into_clear_water_when_dry_routes_are_blocked(self):
        class IsolatedBank(GridWorld):
            def __init__(self, unsafe):
                blocks = {(0, 62, 0): "stone", **{(x, 62, 0): "water" for x in (1, 2, 3)}}
                if unsafe == "roof":
                    blocks[1, 64, 0] = "stone"
                super().__init__(pos=(0.5, 63, 0.5), blocks=blocks)
                self.zombie = {"id": 7, "name": "zombie", "pos": [-4.2, 63.0, 0.5]}
                self.st.update(health=1.0, nearest_hostile={**self.zombie, "dist": 4.7})
                self.unsafe = unsafe

            def get_entities(self, **_):
                entities = [self.zombie]
                if self.unsafe == "occupied":
                    entities.append({"id": 8, "name": "zombie", "pos": [2.5, 63.0, 0.5]})
                return {"entities": entities}

            def control(self, **keys):
                self.calls.append(("control", keys))
                yaw = keys["yaw"]
                x, y, z = self.st["pos"]
                pos = [x - 2.0 * math.sin(yaw), y, z - 2.0 * math.cos(yaw)]
                self.st.update(pos=pos, in_water=True, on_ground=False, submerged=False,
                               nearest_hostile={**self.zombie, "dist": math.dist(pos, self.zombie["pos"])})
                return {"pos": pos, "moved": 2.0}

        for unsafe in (None, "occupied", "roof"):
            with self.subTest(unsafe=unsafe):
                world = IsolatedBank(unsafe)
                ex, state = world.session()
                skill = EmergencyEscape(intent="flee")
                if unsafe is None:
                    drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["control"])
                    self.assertTrue(state.st["in_water"])
                    self.assertGreater(state.pos[0], 2.0)
                else:
                    with self.assertRaisesRegex(Replan, "脱离未完成"):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, [])

    def test_low_health_flee_timeout_with_no_retreat_is_not_completed(self):
        for start_dist, after_dist in ((8.9, 8.9), (8.9, 9.1), (10.0, 10.0)):
            with self.subTest(start_dist=start_dist, after_dist=after_dist):
                world = PursuitWorld(
                    "zombie", start_dist, health=7.0,
                    sprint_moved=0, sprint_dist=start_dist, timeout_dist=after_dist,
                )
                ex, state = world.session()
                start = state.pos
                outcomes = []

                def capture_flee():
                    outcomes.append((yield from _flee_hostile(ex, state)))

                steps = drive(capture_flee(), ex)
                timed_out = next(i for i, step in enumerate(steps) if step.get("error_code") == "timeout")
                recovery = [step for step in steps[timed_out + 1:] if step["op"] == "control"]
                self.assertGreaterEqual(len({step["yaw"] for step in recovery}), 2)
                self.assertEqual(outcomes, [False])
                self.assertEqual(state.pos, start)

                for _ in range(3):
                    skill = EmergencyEscape(intent="flee")
                    with self.assertRaisesRegex(Replan, "脱离未完成"):
                        drive(skill, ex, state)
                    self.assertNotEqual(skill.verify_done(state), "")
                    self.assertEqual(state.pos, start)

    def test_low_health_flee_from_range_requires_new_clearance(self):
        for moved, after_dist, escaped in ((1.5, 8.9, False), (1.5, 9.0, True), (0, 10.9, True)):
            with self.subTest(moved=moved, after_dist=after_dist):
                world = PursuitWorld("zombie", 8.9, health=7.0, sprint_moved=moved, sprint_dist=after_dist)
                ex, state = world.session()
                skill = EmergencyEscape(intent="flee")
                if escaped:
                    drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")
                else:
                    with self.assertRaisesRegex(Replan, "脱离未完成"):
                        drive(skill, ex, state)
                    self.assertNotEqual(skill.verify_done(state), "")

    def test_timeout_preserves_retreat_from_start(self):
        world = PursuitWorld("zombie", 2.0, sprint_moved=2.25, sprint_dist=3.25, timeout_dist=4.5)
        ex, state = world.session()
        result = None

        def capture_flee():
            nonlocal result
            result = yield from _flee_hostile(ex, state)

        steps = drive(capture_flee(), ex)
        self.assertEqual(steps[0]["op"], "control")
        self.assertEqual([step.get("error_code") for step in steps if step["op"] == "move_to"], ["timeout"])
        self.assertEqual([req["stop_on"] for op, req in world.calls if op == "move_to"], [("death",)])
        self.assertTrue(result)

    def test_minimum_retreat_after_timeout_completes_skill(self):
        world = PursuitWorld("zombie", 2.0, sprint_moved=1.5, sprint_dist=3.25, timeout_dist=4.5)
        ex, state = world.session()
        skill = EmergencyEscape(intent="flee")
        steps = drive(skill, ex, state)
        self.assertEqual([step.get("error_code") for step in steps if step["op"] == "move_to"], ["timeout"])
        self.assertEqual(skill.verify_done(state), "")

    def test_native_sprint_finishes_escape_without_pathfinding(self):
        for name, initial_dist, moved, clear_dist in (
            ("creeper", 3.3, 2.4, 4.5),
            ("creeper", 6.0, 0.5, 6.5),
            ("zombie", 1.4, 2.25, 3.65),
        ):
            with self.subTest(name=name, clear_dist=clear_dist):
                world = PursuitWorld(name, initial_dist, sprint_moved=moved, sprint_dist=clear_dist)
                ex, state = world.session()
                skill = EmergencyEscape(intent="flee")
                steps = drive(skill, ex, state)
                self.assertEqual([step["op"] for step in steps], ["control"])
                self.assertEqual(skill.verify_done(state), "")

    def test_sprint_does_not_finish_while_creeper_stays_in_fuse_range(self):
        world = PursuitWorld("creeper", 1.0, sprint_moved=2.4, sprint_dist=2.8)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "脱离未完成"):
            drive(EmergencyEscape(intent="flee"), ex, state)
        self.assertGreater(ex.acts.count("control"), 1)
