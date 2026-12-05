import unittest

from mcagent.client import ApiError
from mcagent.skills.nether import _recover_portal_start
from mcagent.skills.testing import GridWorld, drive


class ShallowWater(GridWorld):
    def __init__(self, *, plug=None, dry=True, items=None, extra=None, **status):
        super().__init__(items=items, blocks={
            (0, 63, 0): "stone", (0, 64, 0): "water",
            (1, 63, 0): "stone" if dry else "water", **(extra or {}),
        })
        self.st.update(dimension="overworld", in_water=True, submerged=False)
        self.st.update(status)
        self.plug = plug

    def place(self, item, pos=None, *, stop_on=None):
        if self.plug is None:
            self.calls.append(("place", {"pos": pos}))
            raise ApiError("place_failed")
        result = super().place(item, pos, stop_on=stop_on)
        if tuple(pos) == self.plug:
            del self.blocks[(0, 64, 0)]
            self.st["in_water"] = False
        return result

    def move_to(self, *args, **kwargs):
        self.st["in_water"] = False
        return super().move_to(*args, **kwargs)


class PortalShallowWaterTests(unittest.TestCase):
    def recover(self, world, *, after_step=None):
        ex, state = world.session()
        landed = None

        def flow():
            nonlocal landed
            recovery = _recover_portal_start(ex, state, state.st)
            while True:
                try:
                    step = next(recovery)
                except StopIteration as end:
                    landed = end.value
                    return
                if after_step:
                    after_step(world, ex)
                yield step

        drive(flow(), ex)
        return landed, ex.acts

    def test_plugs_water_before_trying_dry_neighbor(self):
        source = (-1, 64, 0)
        world = ShallowWater(plug=source, items={"cobblestone": 1}, extra={source: "water"})
        landed, actions = self.recover(world)
        self.assertEqual(actions, ["place"])
        self.assertEqual(world.blocks[source], "cobblestone")
        self.assertFalse(landed["in_water"])

    def test_rejected_plug_falls_back_to_dry_neighbor(self):
        world = ShallowWater(items={"cobblestone": 1}, extra={(-1, 64, 0): "water"})
        landed, actions = self.recover(world)
        self.assertEqual(actions, ["place", "move_to"])
        self.assertEqual(landed["pos"], [1.5, 64, 0.5])

    def test_dry_neighbor_is_preferred_to_digging(self):
        world = ShallowWater(extra={(1, 65, 0): "dirt", (-1, 63, 0): "stone"})
        landed, actions = self.recover(world)
        self.assertEqual(actions, ["move_to"])
        self.assertEqual(landed["pos"], [-0.5, 64, 0.5])

    def test_wont_move_onto_fluid_floor(self):
        self.assertEqual(self.recover(ShallowWater(dry=False)), (None, []))

    def test_light_head_clearance_then_move(self):
        world = ShallowWater(extra={(1, 65, 0): "dirt"})
        landed, actions = self.recover(world)
        self.assertEqual(actions, ["dig", "move_to"])
        self.assertEqual(landed["pos"], [1.5, 64, 0.5])

    def test_wont_dig_into_adjacent_fluid(self):
        world = ShallowWater(extra={(1, 65, 0): "dirt", (2, 65, 0): "lava"})
        self.assertEqual(self.recover(world), (None, []))

    def test_rejects_unsafe_starts(self):
        for hazard in ("on_lava", "in_lava", "submerged", "in_vehicle", "on_fire"):
            with self.subTest(hazard=hazard):
                self.assertEqual(self.recover(ShallowWater(**{hazard: True})), (None, []))

    def test_damage_or_preemption_after_plug_stops_before_move(self):
        for preempt in (False, True):
            with self.subTest(preempt=preempt):
                world = ShallowWater(items={"cobblestone": 1}, extra={(-1, 64, 0): "water"})

                def interrupt(world, ex):
                    if preempt:
                        ex._preempt_epoch += 1
                    else:
                        world.st["health"] -= 1

                self.assertEqual(self.recover(world, after_step=interrupt), (None, ["place"]))
