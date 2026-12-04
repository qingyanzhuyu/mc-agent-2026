"""Starvation may not strand a healthy bot on a verified mine-exit tread."""
import unittest

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills import mine_exit_steps, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive


START = (0.5, 59, 0.5)
ROOFED_START = {(0, 58, 0): "stone", (0, 64, 0): "stone"}


def session(*, control=False, blocks=ROOFED_START):
    world = ScriptedWorld(pos=START, blocks=blocks)
    world.supports = lambda name: control
    world.st.update(food=0, health=12.0, dimension="overworld")
    ex, state = world.session()
    state.drain(world)  # Establish the event cursor before injecting live damage.
    return world, ex, state


def record_hurt(world, state, source, *, damage=1, **extra):
    seq = state.last_seq + 1
    world.queue("events", {"events": [{"type": "hurt", "seq": seq, "source": source,
                                      "health": world.st["health"], "damage": damage, **extra}],
                           "last_seq": seq})
    state.drain(world)


class StarvingMineExitTest(unittest.TestCase):
    def test_starvation_tick_during_movement_does_not_end_the_surface_skill(self):
        for control in (False, True):
            with self.subTest(control=control):
                world, ex, state = session(control=control, blocks={**ROOFED_START, (1, 59, 0): "stone"})
                surface_return.remember_underground(state)
                record_hurt(world, state, "starve")
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")

                def climb(w, *, pos, stop_on, **_):
                    w.st["health"] -= 1
                    record_hurt(w, state, "starve")
                    if "hurt" in (stop_on or ("hurt", "death")):
                        raise ApiError("interrupted", "hurt", {"cause": "hurt"})
                    w.st["pos"] = list(pos)
                    return {"pos": list(pos)}

                if control:
                    def jump(w, **keys):
                        return climb(w, pos=(1.5, 60, 0.5), stop_on=keys.get("stop_on"))

                    world.queue("control", jump, {"released": True})
                else:
                    world.queue("move_to", climb)

                records = drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(surface_return.confirmed_surface(state), (1, 60, 0))
                self.assertEqual(state.hp, 11.0)
                world.assert_exhausted()

    def test_guard_accepts_individual_ticks_before_events_arrive_and_updates_baseline(self):
        world, ex, state = session()
        guard = surface_return._Guard(ex, state)
        self.assertEqual(mine_exit_steps.exit_stop_on(state), ("death",))
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 16.1}
        for hp in (11, 10):
            world.st["health"] = hp
            self.assertEqual(guard.check()["health"], hp)

    def test_limits_keep_hurt_stop_and_abort_at_the_next_check(self):
        for status in ({"health": 4}, {"food": 1}, {"nearest_hostile": {"name": "zombie", "dist": 16}},
                       {"in_water": True}, {"submerged": True}, {"in_lava": True}, {"on_fire": True}):
            with self.subTest(status=status):
                world, ex, state = session()
                guard = surface_return._Guard(ex, state)
                world.st.update(status)
                state.refresh_status(world, max_age_s=0)
                self.assertEqual(mine_exit_steps.exit_stop_on(state), ("hurt", "death"))
                if "food" in status:
                    world.st["health"] -= 1
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    guard.check()

    def test_other_damage_and_large_health_loss_are_not_starvation(self):
        for source, damage, extra in ((None, 2, {}), ("mob_attack", 1, {}), ("fall", 1, {}),
                                      ("lava", 1, {}), ("in_fire", 1, {}), ("drown", 1, {}),
                                      ("in_wall", 1, {}), ("starve", 1, {"source_entity": {"id": 3}}),
                                      ("starve", 2, {})):
            with self.subTest(source=source, damage=damage, extra=extra):
                world, ex, state = session()
                guard = surface_return._Guard(ex, state)
                world.st["health"] -= damage
                if source:
                    record_hurt(world, state, source, damage=damage, **extra)
                    self.assertEqual(mine_exit_steps.exit_stop_on(state), ("hurt", "death"))
                with self.assertRaisesRegex(Replan, "返表遇险"):
                    guard.check()

    def test_partial_movement_receipt_is_checked_against_live_health_and_cause(self):
        dest = (1, 60, 0)
        for cause, source in (("hurt", "starve"), ("hurt", "arrow"), ("hurt", None), ("stop", "starve")):
            with self.subTest(cause=cause, source=source):
                world, ex, state = session(blocks={**ROOFED_START, (1, 59, 0): "stone"})
                record_hurt(world, state, "starve")  # An old starvation tick cannot excuse a new unknown hit.
                guard = surface_return._Guard(ex, state)

                def partial(w, **_):
                    w.st["health"] -= 1
                    if source:
                        record_hurt(w, state, source)
                    return {"pos": list(START), "interrupted_by": cause}

                world.queue("move_to", partial)
                outcome = []

                def attempt():
                    outcome.append((yield from mine_exit_steps.execute_step(
                        guard, (0, 59, 0), mine_exit_steps.Step(dest), set())))

                if cause == "hurt" and source == "starve":
                    drive(attempt(), ex)
                    self.assertEqual(outcome, [((0, 59, 0), "短阶未登上")])
                else:
                    with self.assertRaises(Replan):
                        drive(attempt(), ex)
                world.assert_exhausted()
