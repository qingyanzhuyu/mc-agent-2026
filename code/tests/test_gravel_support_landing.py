"""C-1571: a tread ending on a thick dry gravel/sand deposit is valid footing.

ep-001064/1066 的矿道底落在 3~5 格厚的砂砾层上：`_Guard.landing()` 与
`secure_footing` 只向下看 2 格就判“未确认干燥承重脚格”，return_to_surface
连续 3 次 0 动作失败后触发 600 秒区域封禁，整段到最后都在原地空转。
"""
import unittest

from mcagent.skills import brake_remedies, mine_exit_steps as steps, mine_return, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive

STANCE = (0, 40, 0)


def deposit_world(kind="gravel", *, thick=True):
    """The stance rests on `kind`: a solid deposit down to stone, or a cap over air."""
    if thick:
        blocks = {(0, y, 0): kind for y in range(36, 40)}
        blocks[(0, 35, 0)] = "stone"
    else:
        blocks = {(0, 39, 0): kind, (0, 38, 0): kind}
    blocks[(1, 39, 0)] = "stone"
    blocks[(-1, 39, 0)] = "stone"
    return ScriptedWorld(pos=(0.5, 40, 0.5), blocks=blocks)


class GravitySupportTest(unittest.TestCase):
    def test_solid_deposit_below_the_two_layer_cap_holds_the_stance(self):
        for kind in ("gravel", "sand", "red_sand"):
            with self.subTest(kind=kind):
                world = deposit_world(kind)
                ex, state = world.session()
                read = lambda cells: steps.read(ex, cells, force=True)
                blocks = steps.read(ex, steps.stance_cells(STANCE), force=True)

                self.assertTrue(steps.intact_gravity_footing(read, STANCE, blocks))
                self.assertTrue(steps.supported_gravity_floor(
                    read, (0, 39, 0), {"name": kind, "diggable": True}))

    def test_thin_cap_over_air_is_still_rejected(self):
        world = deposit_world(thick=False)
        ex, state = world.session()
        read = lambda cells: steps.read(ex, cells, force=True)
        blocks = steps.read(ex, steps.stance_cells(STANCE), force=True)

        self.assertFalse(steps.intact_gravity_footing(read, STANCE, blocks))
        self.assertFalse(steps.supported_gravity_floor(
            read, (0, 39, 0), {"name": "gravel", "diggable": True}))


class LandingGateTest(unittest.TestCase):
    def test_guard_landing_accepts_a_supported_gravel_floor(self):
        world = deposit_world()
        ex, state = world.session()

        st, cell = surface_return._Guard(ex, state).landing()

        self.assertEqual(cell, STANCE)
        self.assertEqual(st.get("pos"), [0.5, 40, 0.5])

    def test_guard_landing_still_rejects_a_thin_gravel_cap(self):
        world = deposit_world(thick=False)
        ex, state = world.session()

        with self.assertRaises(surface_return._LandingUnavailable):
            surface_return._Guard(ex, state).landing()


class FootingRemedyTest(unittest.TestCase):
    def test_secure_footing_accepts_the_same_supported_gravel_stance(self):
        world = deposit_world()
        ex, state = world.session()

        flow = brake_remedies.secure_footing(ex, state)
        records = drive(flow, ex)

        self.assertEqual(records, [])
        self.assertEqual(world.calls, [])

    def test_secure_footing_still_rejects_a_thin_gravel_cap(self):
        world = deposit_world(thick=False)
        ex, state = world.session()

        flow = brake_remedies.secure_footing(ex, state)
        try:
            while True:
                next(flow)
        except StopIteration as done:
            self.assertFalse(done.value)


class GravelBottomAscentTest(unittest.TestCase):
    stair = [(x, 52 - x, 0) for x in range(12)]

    def test_recorded_stair_from_a_gravel_deposit_reaches_the_surface(self):
        bottom, top = self.stair[-1], self.stair[0]
        blocks = {(x, y - 1, z): "stone" for x, y, z in self.stair}
        for y in range(bottom[1] - 1, bottom[1] - 5, -1):
            blocks[(bottom[0], y, bottom[2])] = "gravel"
        blocks[(bottom[0], bottom[1] - 5, bottom[2])] = "stone"
        blocks.update({(x, y + 3, z): "stone" for x, y, z in self.stair[1:]})
        world = GridWorld(pos=(bottom[0] + 0.5, bottom[1], bottom[2] + 0.5), blocks=blocks,
                          items={"stone_pickaxe": 1, "cobblestone": 64})
        ex, state = world.session()
        mine_return.record_mine_trail(
            state, [(x + 0.5, y, z + 0.5) for x, y, z in self.stair],
            scope=state.world_scope(), dry_descent=True,
        )
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(block_cell(state.pos), top)
