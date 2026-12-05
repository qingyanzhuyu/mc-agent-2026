"""C-1575: a gateway placement may step the bot while the minimum ring is placed."""
from __future__ import annotations

import unittest

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.nether_portal import Frame, _step_into_reach, build_pattern
from mcagent.skills.surface_departure import recover_surface_departure
from mcagent.skills.testing import GridWorld, drive
from test_portal_site import _CampWorld
from test_surface_departure import _PitWorld

_FRAME = Frame((-1, 64, 1), "x")
_STAND = (0, 64, -1)
_POSE = [0.5, 64.0, -0.5]
_CORNERS = (_FRAME.at(0, 0), _FRAME.at(3, 0), _FRAME.at(0, 4), _FRAME.at(3, 4))


class _DriftWorld(_CampWorld):
    """Place then leave the bot where the gateway put it, like a goNear tug."""

    def __init__(self, case, *, drift=None, after=2, restores=True, extra=None, **status):
        super().__init__(case, items={"obsidian": 10}, extra=extra)
        self.drift = drift
        self.after = after
        self.places = 0
        self.updates = status
        self.restores = restores

    def place(self, item, pos=None, *, stop_on=None):
        receipt = super().place(item, pos, stop_on=stop_on)
        self.places += 1
        if self.drift is not None and self.places == self.after:
            self.st.update(pos=list(self.drift), **self.updates)
        return receipt

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *,
                stop_on=None):
        if not self.restores and pos is not None and [float(v) for v in pos] == _POSE:
            # The walk back is not confirmed: the server leaves the bot on the drifted cell.
            return super().move_to(pos=list(self.st["pos"]))
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout,
                               stop_on=stop_on)


class PortalPatternDriftTests(unittest.TestCase):
    def _build(self, world):
        ex, state = world.session()
        drive(build_pattern(ex, state, _FRAME, stand=_STAND), ex)
        return ex, state

    def _assert_ring(self, world):
        self.assertEqual([world.blocks.get(cell) for cell in _FRAME.ring], ["obsidian"] * 10)
        for corner in _CORNERS:
            self.assertNotIn(corner, world.blocks, "borrowed corner was left behind")

    def test_short_drift_walks_back_to_the_witnessed_stance_and_finishes_the_ring(self):
        # ep-001082: the gateway placed a ring block and left the bot one cell up and across.
        world = _DriftWorld(self, drift=(1.5, 65.0, -0.5), extra={(1, 64, -1): "stone"})
        ex, _ = self._build(world)
        self._assert_ring(world)
        self.assertEqual(world.st["pos"], _POSE)
        self.assertEqual([args["pos"] for name, args in world.calls if name == "move_to"], [_POSE])
        self.assertEqual(ex.acts.count("move_to"), 1)

    def test_unreachable_old_pose_adopts_the_new_dry_cell_and_replans_the_ring(self):
        world = _DriftWorld(self, drift=(1.5, 64.0, -0.5), restores=False)
        ex, _ = self._build(world)
        self._assert_ring(world)
        self.assertEqual(world.st["pos"], [1.5, 64.0, -0.5])

    def test_drift_beyond_three_cells_still_gives_up(self):
        world = _DriftWorld(self, drift=(5.5, 64.0, -0.5))
        with self.assertRaisesRegex(Replan, "补框时施工站位或维度已变化"):
            self._build(world)

    def test_drift_with_damage_still_gives_up(self):
        world = _DriftWorld(self, drift=(1.5, 64.0, -0.5), health=15)
        with self.assertRaisesRegex(Replan, "补框时施工站位或维度已变化"):
            self._build(world)

    def test_drift_into_water_still_gives_up(self):
        world = _DriftWorld(self, drift=(1.5, 64.0, -0.5), in_water=True)
        with self.assertRaisesRegex(Replan, "补框时施工站位或维度已变化"):
            self._build(world)

    def test_drift_into_the_frame_interior_still_gives_up(self):
        world = _DriftWorld(self, drift=(1.5, 65.0, 1.5))
        with self.assertRaisesRegex(Replan, "补框时施工站位或维度已变化"):
            self._build(world)


class ReachStepTests(unittest.TestCase):
    def test_a_target_just_outside_4_2_eye_reach_steps_one_cell_closer(self):
        floor = {(x, 63, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks=floor)
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        status = state.refresh_status(ex.client, max_age_s=0)
        drive(_step_into_reach(ex, state, status, (4, 66, 1), frozenset()), ex)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(state.pos, [1.5, 64.0, 0.5])


class _MineTunnelWorld(GridWorld):
    """A two-high corridor under a broad stone mine roof, no surface anchor recorded."""

    def __init__(self):
        blocks = {(x, y, z): "stone" for x in range(-8, 9) for y in range(45, 53) for z in range(-8, 9)}
        for x in range(-6, 7):
            del blocks[x, 50, 0]
            del blocks[x, 51, 0]
        super().__init__(pos=(0.5, 50.0, 0.5), blocks=blocks)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)


class MineTunnelDepartureTests(unittest.TestCase):
    def test_roofed_mine_stance_keeps_the_route_diagnosis_instead_of_a_surface_departure(self):
        world = _MineTunnelWorld()
        ex, state = world.session()
        self.assertEqual(drive(recover_surface_departure(ex, state), ex), [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.pos, [0.5, 50.0, 0.5])

    def test_a_roofed_surface_pit_without_a_mine_roof_signal_still_reports_the_block(self):
        world = _PitWorld(wall="bedrock", roof=True)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(recover_surface_departure(ex, state), ex)


if __name__ == "__main__":
    unittest.main()
