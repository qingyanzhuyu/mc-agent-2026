"""A surface-confirmed ascent can preserve a deep shaft across mining skills."""
import unittest

from mcagent.client import ApiError
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.mine_shaft import cool_shaft_entry, navigate_to_shaft, saved_shaft_route
from mcagent.skills.sightline import block_cell
from mcagent.skills.surface_return import ReturnToSurface
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


# A turn and a level landing at the handoff between two mining skills.
ASCENT = [(y, y, 0) for y in range(32)] + [(31, 31, 1)] + [(31, y, y - 30) for y in range(32, 63)]
OLD_ENTRY = (-5, 63, 0)


def center(cell):
    x, y, z = cell
    return x + 0.5, y, z + 0.5


class MineReturnShaftTests(unittest.TestCase):
    def session(self, *, old_y=45, cooling=False, known=True):
        blocks = {(x, y - 1, z): "stone" for x, y, z in ASCENT}
        blocks.update({(x, y + 3, z): "stone" for x, y, z in ASCENT[:-1]})
        world = GridWorld(pos=center(ASCENT[0]), blocks=blocks)
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        memo = memo_for(state)
        if old_y is not None:
            memo.set_mine_shaft(OLD_ENTRY, lowest_pos=(-5, old_y, 5))
        if cooling:
            cool_shaft_entry(state, OLD_ENTRY, dimension="overworld")
        if known:
            wps = list(map(center, reversed(ASCENT)))
            record_mine_trail(state, wps[:32], scope=state.world_scope())
            record_mine_trail(state, wps[31:], scope=state.world_scope(), extend=True)
        return world, ex, state

    def test_known_ascent_replaces_shallow_primary_and_next_descent_reaches_bottom(self):
        _, ex, state = self.session()
        records = drive(ReturnToSurface(), ex, state)
        self.assertTrue(any(record.get("reason") == "return_mine_trail" for record in records))
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        shaft = memo_for(state).get_mine_shaft()
        self.assertEqual(shaft["entry"], list(ASCENT[-1]))
        self.assertEqual((shaft["lowest_y"], shaft["lowest_pos"]), (0, list(ASCENT[0])))
        self.assertEqual(saved_shaft_route(shaft), ASCENT[::-1])

        drive(navigate_to_shaft(ex, state, target_y=-58), ex)
        self.assertEqual(block_cell(state.pos), ASCENT[0])

    def test_failed_shortcut_retries_recorded_treads_without_cutting_new_stairs(self):
        for error, progress in (("path_not_found", 0), (None, 0), ("path_not_found", 3)):
            with self.subTest(error=error, progress=progress):
                world, ex, state = self.session()
                move = world.move_to
                attempts = []

                def short_moves_only(*args, pos, rng=1, **kwargs):
                    target = block_cell(pos)
                    attempts.append((target, rng))
                    if abs(target[0] - block_cell(world.st["pos"])[0]) > 1:
                        if error:
                            world.st["pos"] = list(center(ASCENT[progress]))
                            raise ApiError(error, "cannot path to the distant tread")
                        return {"pos": list(world.st["pos"])}
                    return move(*args, pos=pos, rng=rng, **kwargs)

                world.move_to = short_moves_only
                records = drive(ReturnToSurface(), ex, state, max_steps=120)
                self.assertGreater(attempts[0][0][0], 1)
                self.assertEqual(attempts[1:], [(cell, 0) for cell in ASCENT[progress + 1:]])
                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertNotIn("dig", ex.acts)
                self.assertNotIn("mine_surface_tread", [record.get("reason") for record in records])
                self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), ASCENT[::-1])

    def test_ranged_move_saves_actual_lower_exit_not_unreached_waypoint(self):
        world, ex, state = self.session()
        exit_cell = ASCENT[-2]
        x, y, z = exit_cell
        del world.blocks[(x, y + 3, z)]
        move = world.move_to

        def stop_short(*args, pos=None, **kwargs):
            if block_cell(pos) == ASCENT[-1]:
                pos = center(exit_cell)
            return move(*args, pos=pos, **kwargs)

        world.move_to = stop_short
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["pos"], list(exit_cell))
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), ASCENT[-2::-1])

    def test_open_stair_ascent_can_create_first_primary_without_memory_trail(self):
        _, ex, state = self.session(old_y=None, known=False)
        records = drive(ReturnToSurface(), ex, state)
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), ASCENT[::-1])

    def test_only_cooling_allows_replacing_a_deeper_primary(self):
        for cooling in (False, True):
            with self.subTest(cooling=cooling):
                _, ex, state = self.session(old_y=-20, cooling=cooling)
                self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
                shaft = memo_for(state).get_mine_shaft()
                self.assertEqual(shaft["entry"], list(ASCENT[-1] if cooling else OLD_ENTRY))
                self.assertEqual(shaft["lowest_y"], 0 if cooling else -20)

    def test_ranged_hop_does_not_certify_a_blocked_intermediate_tread(self):
        world, ex, state = self.session()
        world.blocks[ASCENT[2]] = "water"
        # The gateway reports the requested landing, not which side of the corridor it used.
        self.assertEqual(drive(ReturnToSurface(), ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(memo_for(state).get_mine_shaft()["entry"], list(OLD_ENTRY))

    def test_abort_does_not_publish_a_partly_walked_shaft(self):
        _, ex, state = self.session()
        skill = ReturnToSurface()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["reason"], "return_mine_trail")
        skill.abort()
        self.assertEqual(memo_for(state).get_mine_shaft()["entry"], list(OLD_ENTRY))
