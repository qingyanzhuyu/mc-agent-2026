"""C-1305: emergency retreat uses only a checked route or grounded pillar."""
from __future__ import annotations

import math
import unittest

from mcagent.skills.escape import _flee_hostile
from mcagent.skills.escape_refuge import try_escape_refuge
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class RefugeWorld(GridWorld):
    def __init__(self, name="skeleton", *, items=None, mob_pos=(-4.5, 64.0, 3.5)):
        super().__init__(items=items, blocks={(x, 63, z): "stone" for x in range(-6, 7) for z in range(-6, 7)})
        self.st.update(dimension="overworld", in_water=False, submerged=False)
        self.mobs = [{"id": 1, "name": name, "pos": mob_pos}]
        self.break_cover_on_move = False
        self.leave_airborne = False
        self.shooter_on_first_place = False

    def status(self, timeout=10):
        st = super().status(timeout)
        st["nearest_hostile"] = min(
            ({**mob, "dist": math.dist(st["pos"], mob["pos"])} for mob in self.mobs),
            key=lambda mob: mob["dist"], default=None,
        )
        return st

    def get_entities(self, radius, types=None):
        return {"entities": [mob for mob in self.mobs if math.dist(self.st["pos"], mob["pos"]) <= radius]}

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        if self.break_cover_on_move:
            self.blocks.pop((3, 66, 0), None)
        return result

    def place(self, item, pos=None, *, stop_on=None):
        self.st["pos"][1] = pos[1] + 1.0
        self.st["on_ground"] = not self.leave_airborne
        if self.shooter_on_first_place and len(self.mobs) == 1:
            self.mobs.append({"id": 2, "name": "skeleton", "pos": (6.5, 64.0, 0.5)})
        return super().place(item, pos, stop_on=stop_on)

    def add_cover(self):
        self.blocks[(3, 66, 0)] = "stone"
        for x in (1, 2):
            for y in (63, 64, 65):
                self.blocks[x, y, 1] = "stone"


def retreat(world, *, camp=False, mine=False, integrated=False):
    ex, state = world.session()
    if camp:
        memo_for(state).set_camp((3, 64, 0), shelter_tier=1)
    if mine:
        waypoints = ((2, 64, 0), (3, 63, 0))
        memo_for(state).set_mine_shaft(waypoints[0], lowest_pos=waypoints[-1], route=waypoints)
    result = []

    def flow():
        if integrated:
            result.append((yield from _flee_hostile(ex, state)))
        else:
            st = state.st
            result.append((yield from try_escape_refuge(ex, state, st, st["nearest_hostile"], ranged=False)))

    records = drive(flow(), ex)
    return result[0], records, ex.acts


class EscapeRefugeTests(unittest.TestCase):
    def test_known_shelter_before_open_flee(self):
        world = RefugeWorld(items={"cobblestone": 2})
        world.add_cover()
        ex, state = world.session()
        memo_for(state).set_camp((3, 64, 0), shelter_tier=1)
        skill = EmergencyEscape(intent="flee")
        records = drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(records[-1]["op"], "hold_escape_refuge")
        self.assertEqual(records[-1]["refuge"], "shelter")
        self.assertEqual(world.st["pos"], [3.5, 64.0, 0.5])

    def test_known_mine_uses_the_first_dry_covered_tread_not_just_mouth(self):
        world = RefugeWorld()
        world.add_cover()
        del world.blocks[3, 63, 0]
        world.blocks[3, 62, 0] = "stone"
        ok, records, actions = retreat(world, mine=True)
        self.assertTrue(ok)
        self.assertEqual(actions, ["move_to", "move_to"])
        self.assertEqual([entry["pos"] for _, entry in world.calls], [[2.5, 64.0, 0.5], [3.5, 63.0, 0.5]])
        self.assertEqual(records[-1]["refuge"], "mine")

    def test_refuse_unknown_or_hazardous_route_even_when_cover_exists(self):
        for bad_floor in ("air", "water", "lava", "unknown", "oak_slab"):
            with self.subTest(bad_floor=bad_floor):
                world = RefugeWorld()
                world.add_cover()
                world.blocks[1, 63, 0] = bad_floor
                ok, records, actions = retreat(world, camp=True)
                self.assertIsNone(ok)
                self.assertEqual(records, [])
                self.assertEqual(actions, [])

    def test_refuse_route_towards_second_hostile_or_burst_range_creeper(self):
        for mob in ({"id": 2, "name": "zombie", "pos": (4.5, 64.0, 0.5)},
                    {"id": 2, "name": "creeper", "pos": (-5.5, 64.0, 0.5)}):
            with self.subTest(mob=mob):
                world = RefugeWorld()
                world.add_cover()
                world.mobs.append(mob)
                ok, _, actions = retreat(world, camp=True)
                self.assertIsNone(ok)
                self.assertEqual(actions, [])

    def test_cover_removed_during_move_is_not_completion(self):
        world = RefugeWorld()
        world.add_cover()
        world.break_cover_on_move = True
        ok, records, actions = retreat(world, camp=True)
        self.assertFalse(ok)
        self.assertEqual(actions, ["move_to"])
        self.assertNotIn("hold_escape_refuge", [record["op"] for record in records])

    def test_solid_cover_does_not_count_if_ground_pursuer_can_follow_at_close_range(self):
        world = RefugeWorld("zombie")
        world.add_cover()
        ok, _, actions = retreat(world, camp=True)
        self.assertIsNone(ok)
        self.assertEqual(actions, [])

    def test_two_cobblestone_pillar_requires_verified_grounding(self):
        for airborne in (False, True):
            with self.subTest(airborne=airborne):
                world = RefugeWorld("zombie", items={"cobblestone": 2}, mob_pos=(-4.5, 64.0, 0.5))
                world.leave_airborne = airborne
                ok, records, actions = retreat(world)
                self.assertEqual(ok, not airborne)
                self.assertEqual(actions, ["place", "place"])
                self.assertEqual(world.blocks[0, 64, 0], "cobblestone")
                self.assertEqual(world.blocks[0, 65, 0], "cobblestone")
                self.assertEqual(any(record["op"] == "hold_escape_refuge" for record in records), not airborne)

    def test_two_high_pillar_is_tried_before_running_on_open_ground(self):
        world = RefugeWorld("zombie", items={"cobblestone": 2})
        ok, records, actions = retreat(world, integrated=True)
        self.assertTrue(ok)
        self.assertEqual(actions, ["place", "place"])
        self.assertEqual(records[-1]["refuge"], "pillar")

    def test_new_shooter_between_placements_aborts_and_releases_jump(self):
        world = RefugeWorld("zombie", items={"cobblestone": 2})
        world.shooter_on_first_place = True
        ok, records, actions = retreat(world)
        self.assertFalse(ok)
        self.assertEqual(actions, ["place"])
        self.assertFalse(world.st["jumping"])
        self.assertNotIn("hold_escape_refuge", [record["op"] for record in records])

    def test_no_pillar_against_climbing_ranged_or_blast_threats(self):
        for name in ("spider", "cave_spider", "skeleton", "drowned", "creeper", "phantom"):
            with self.subTest(name=name):
                world = RefugeWorld(name, items={"cobblestone": 2})
                ok, _, actions = retreat(world)
                self.assertIsNone(ok)
                self.assertEqual(actions, [])

    def test_pillar_avoids_cliff_and_obstructed_jump(self):
        for cell, name in (((1, 63, 0), "air"), ((0, 67, 0), "stone"), ((1, 64, 0), "stone")):
            with self.subTest(cell=cell):
                world = RefugeWorld("zombie", items={"cobblestone": 2})
                world.blocks[cell] = name
                ok, _, actions = retreat(world)
                self.assertIsNone(ok)
                self.assertEqual(actions, [])
