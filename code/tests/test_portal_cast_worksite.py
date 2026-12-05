"""Self-leveling a cast site must budget and use only witnessed dry construction cells."""
import unittest
from math import floor

from mcagent.runtime import Replan
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_cast import _guard, _put
from mcagent.skills.nether_portal import Frame
from mcagent.skills.nether_portal_site import plan_worksite
from mcagent.skills.nether_site import _above, _ground, _step_head
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_portal_site import _BucketActions, _CampWorld, _SOLID, _backing, _face

_START = (0, 64, 0)
_FRAME = Frame((-1, 64, 1), "x")
_FRONT = (0, -1)
_LOW = (-1, 63, 0)
_RAISED = (1, 64, 0)


class _UnevenCastWorld(_CampWorld):
    def __init__(self, case, *, cobble=20):
        self.sources = {(x, 63, z) for x in (-10, -7, -4) for z in (-8, -5, -2)}
        natural_face = _face(_FRAME) | _backing(_FRAME, _FRONT)
        super().__init__(case, items={"dirt": 0, "cobblestone": cobble, "water_bucket": 1, "lava_bucket": 1},
                         extra={**dict.fromkeys(natural_face, "stone"), **dict.fromkeys(self.sources, "lava"),
                                _ground(_LOW): "stone", _RAISED: "dirt"}, observed=self.sources)
        self.st["pos"] = [0.5, 64, 0.5]
        del self.blocks[_LOW]
        self.properties.update(dict.fromkeys(self.sources, {"level": 0}))
        self.placed = set()
        self.high_water = 0

    def move_to(self, x=None, z=None, *, pos, **kwargs):
        previous, dest = (tuple(map(floor, p)) for p in (self.st["pos"], pos))
        self.case.assertLessEqual(abs(dest[1] - previous[1]), 1)
        if any(name == "lava" and cell not in self.sources for cell, name in self.blocks.items()):
            # Use exact stair moves when a filled mold is live; resupply can use
            # longer existing dry landmark legs before pouring the next block.
            self.case.assertEqual(abs(dest[0] - previous[0]) + abs(dest[2] - previous[2]), 1)
        for cell in (previous, dest):
            self.case.assertIn(self.blocks.get(_ground(cell)), _SOLID)
            self.case.assertNotIn(cell, self.blocks)
            self.case.assertNotIn(_above(cell), self.blocks)
        if (head := _step_head(previous, dest)) is not None:
            self.case.assertNotIn(head, self.blocks)
        return GridWorld.move_to(self, pos=pos, **kwargs)

    def place(self, item, pos=None, *, stop_on=None):
        self.case.assertEqual(item, "cobblestone")
        answer = super().place(item, pos, stop_on=stop_on)
        self.placed.add(tuple(pos))
        self.high_water = max(self.high_water, len(self.placed))
        return answer

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        answer = super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)
        if tuple(pos) in self.placed:
            self.case.assertTrue(collect)
            self.placed.remove(tuple(pos))
        return answer


class PortalCastWorksiteTests(unittest.TestCase):
    def test_high_placement_restores_the_original_cast_pose_only_from_safe_dry_ground(self):
        target = (2, 68, 0)
        centered = [0.7, 64, 0.5]
        neighbor = [1.5, 64, 0.5]
        for start, drift, status_changes, unsafe_floor, restores in (
            (centered, neighbor, {}, None, True),
            ([0.4, 64, 0.5], neighbor, {}, None, True),
            (centered, neighbor, {"in_water": True}, None, False),
            # C-1563: one point of damage is not "hurt"; four is.
            (centered, neighbor, {"health": 19}, None, True),
            (centered, neighbor, {"health": 16}, None, False),
            # The drifted cell itself must have a dry solid floor.
            (centered, neighbor, {}, (1, 63, 0), False),
            ([0.2, 64, 0.5], [1.9, 64, 0.5], {}, None, True),
            ([0.95, 64, 0.5], [2.5, 64, 0.5], {}, None, True),
            (centered, [4.6, 64, 0.5], {}, None, False),
        ):
            with self.subTest(start=start, drift=drift, status=status_changes, missing_floor=unsafe_floor):
                world = _CampWorld(self, items={"cobblestone": 2}, extra={(2, 68, 1): "stone"})
                world.st["pos"] = start.copy()
                ex, state = world.session()
                place = world.place

                def approach_then_place(item, pos=None, *, stop_on=None):
                    result = place(item, pos, stop_on=stop_on)
                    world.st.update(pos=drift.copy(), **status_changes)
                    if unsafe_floor:
                        del world.blocks[unsafe_floor]
                    return result

                world.place = approach_then_place
                placed = []
                attempt = _put(ex, state, target, "cobblestone", placed,
                               lambda: _guard(ex, state, (0, 64, 0), 20))
                if restores:
                    drive(attempt, ex, state)
                    self.assertEqual(ex.acts, ["place", "move_to"])
                    self.assertEqual(world.st["pos"], start)
                else:
                    with self.assertRaisesRegex(Replan, "站位不稳"):
                        drive(attempt, ex, state)
                    self.assertEqual(ex.acts, ["place"])
                self.assertEqual(placed, [target])
                self.assertEqual(world.blocks[target], "cobblestone")

    def test_gateway_drift_keeps_a_dry_new_stance_when_the_old_floor_is_gone(self):
        target = (2, 68, 0)
        world = _CampWorld(self, items={"cobblestone": 2}, extra={(2, 68, 1): "stone"})
        world.st["pos"] = [0.7, 64, 0.5]
        ex, state = world.session()
        place = world.place

        def approach_then_place(item, pos=None, *, stop_on=None):
            result = place(item, pos, stop_on=stop_on)
            world.st.update(pos=[1.5, 64, 0.5])
            del world.blocks[(0, 63, 0)]
            return result

        world.place = approach_then_place
        placed = []
        drive(_put(ex, state, target, "cobblestone", placed,
                   lambda: _guard(ex, state, (0, 64, 0), 20)), ex, state)
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(world.st["pos"], [1.5, 64, 0.5])
        self.assertEqual(placed, [target])

    def test_drift_into_a_frame_cell_walks_back_instead_of_adopting(self):
        target = (2, 68, 0)
        world = _CampWorld(self, items={"cobblestone": 2}, extra={(2, 68, 1): "stone"})
        world.st["pos"] = [0.7, 64, 0.5]
        ex, state = world.session()
        place = world.place

        def approach_then_place(item, pos=None, *, stop_on=None):
            result = place(item, pos, stop_on=stop_on)
            world.st.update(pos=[1.5, 64, 0.5])
            return result

        world.place = approach_then_place
        placed = []
        drive(_put(ex, state, target, "cobblestone", placed,
                   lambda: _guard(ex, state, (0, 64, 0), 20, reserved=((1, 64, 0),))), ex, state)
        self.assertEqual(ex.acts, ["place", "move_to"])
        self.assertEqual(world.st["pos"], [0.7, 64, 0.5])
        self.assertEqual(placed, [target])

    def test_third_frame_place_drift_restores_the_stance_instead_of_aborting(self):
        target_cells = ((2, 68, 0), (2, 69, 0), (2, 70, 0))
        floor = {(x, 67, z): "stone" for x in range(-3, 4) for z in range(-3, 4)}
        world = _CampWorld(self, items={"cobblestone": 3}, extra={**floor, (2, 68, 1): "stone"})
        world.st["pos"] = [0.5, 68, 0.5]
        ex, state = world.session()
        place = world.place
        calls = []

        def drift_on_third(item, pos=None, *, stop_on=None):
            result = place(item, pos, stop_on=stop_on)
            calls.append(tuple(pos))
            if len(calls) == 3:
                world.st.update(pos=[1.5, 68, 0.5])
            return result

        world.place = drift_on_third

        def place_three():
            placed = []
            for cell in target_cells:
                yield from _put(ex, state, cell, "cobblestone", placed,
                               lambda: _guard(ex, state, (0, 68, 0), 20))

        drive(place_three(), ex, state)
        self.assertEqual(ex.acts, ["place", "place", "place", "move_to"])
        self.assertEqual(world.st["pos"], [0.5, 68, 0.5])
        self.assertEqual([world.blocks[cell] for cell in target_cells], ["cobblestone"] * 3)

    def test_levels_both_sides_and_casts_entire_ring_using_twenty_cobble(self):
        world = _UnevenCastWorld(self)
        ex, state = world.session()
        actions = _BucketActions(self, world.sources)
        for source in world.sources:
            memo_for(state).record_seen("lava_source", "lava", source)
        world.queue("interact", *([actions] * 39), _CampWorld.ignite)

        drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=1600)

        self.assertEqual(actions.poured, set(_FRAME.ring))
        self.assertEqual(actions.recovered, set(_FRAME.ring))
        self.assertEqual(len(actions.fetched), 9)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("cobblestone"), 19)
        self.assertEqual(world.placed, {_LOW})
        self.assertEqual(world.high_water, 20)
        self.assertNotIn(_RAISED, world.blocks)
        self.assertEqual(world.frame, _FRAME)
        self.assertTrue(all(world.blocks.get(p) == "nether_portal" for p in _FRAME.inside))
        self.assertTrue(all(world.blocks.get(p) == "stone" for p in _backing(_FRAME, _FRONT)))
        world.assert_exhausted()

    def test_plan_rejects_one_block_less_than_the_measured_peak(self):
        world = _UnevenCastWorld(self)
        ex, state = world.session()
        site = plan_worksite(ex, state, _START, _FRAME, _FRONT, (_START,), cast=True)
        self.assertIsNotNone(site)
        world.items["cobblestone"] = 19
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self.assertIsNone(plan_worksite(ex, state, _START, _FRAME, _FRONT, (_START,), cast=True))
        self.assertFalse(world.placed)
        self.assertEqual(ex.acts, [])

    def test_rejects_unfounded_or_fluid_gap_before_excavation(self):
        for hazard in (None, "lava"):
            with self.subTest(hazard=hazard):
                world = _UnevenCastWorld(self)
                if hazard is None:
                    del world.blocks[_ground(_LOW)]
                else:
                    world.blocks[_LOW] = hazard
                ex, state = world.session()
                self.assertIsNone(plan_worksite(ex, state, _START, _FRAME, _FRONT, (_START,), cast=True))
                self.assertEqual(ex.acts, [])

    def test_rejects_missing_cooling_chute_evidence(self):
        world = _UnevenCastWorld(self)
        world.unloaded.add(_above(_above(_FRAME.at(1, 4))))
        ex, state = world.session()
        self.assertIsNone(plan_worksite(ex, state, _START, _FRAME, _FRONT, (_START,), cast=True))
        self.assertEqual(ex.acts, [])
