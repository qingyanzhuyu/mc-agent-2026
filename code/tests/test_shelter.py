from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills import spawn_shelter
from mcagent.skills.shelter_site import shelter_passage
from mcagent.skills.sightline import block_cell
from mcagent.skills.spawn_shelter import BuildSpawnShelter, shelter_blueprint
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import ShelterWork, memo_for
from tests.test_spawn_shelter_exit import _ExitWorld

_CENTER = (0, 64, 0)
_DIRECTION = (0, 1)
_PASSAGE = shelter_passage(_CENTER, _DIRECTION)
_BP = shelter_blueprint(*_CENTER, direction=_DIRECTION)
_RIM = {cell for cell in _BP["roof_cells"] if max(abs(cell[0]), abs(cell[2])) == 2}
_MISSING = _RIM - {(_PASSAGE[1][0], _CENTER[1] + 2, _PASSAGE[1][2])}
_CONFIRMED = (set(_BP["wall_cells"]) | set(_BP["roof_cells"])) - _MISSING


class ShelterRoofTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))

    def test_new_shell_builds_rim_from_outside_and_leaves_a_walkable_exit(self):
        world = _ExitWorld()
        ex, state = world.session()
        skill = BuildSpawnShelter()
        steps = drive(skill, ex, state)

        rim_steps = [s for s in steps if s["op"] == "place" and tuple(s["pos"]) in _RIM]
        self.assertCountEqual([tuple(s["pos"]) for s in rim_steps], _RIM)
        first_rim = steps.index(rim_steps[0])
        self.assertTrue(any(s["op"] == "move_to" and block_cell(s["pos"]) == _PASSAGE[-1]
                            for s in steps[:first_rim]))
        self.assertFalse(any(s.get("error_code") == "no_safe_stance" for s in steps))
        self.assertTrue(world._connected(_CENTER, _PASSAGE[-1]))
        self.assertEqual(block_cell(state.pos), _PASSAGE[-1])
        self.assertEqual(skill.verify_done(state), "")

    def test_resume_after_both_wall_layers_uses_the_real_doorway_to_repair_rim(self):
        for door in (False, True):
            with self.subTest(door=door):
                world = _ExitWorld(obstacles=dict.fromkeys(_CONFIRMED, "cobblestone"))
                if door:
                    world.door = _PASSAGE[1]
                    world.blocks.update(dict.fromkeys(_BP["door_cells"], "oak_door"))
                ex, state = world.session()
                memo_for(state).record_shelter_work(ShelterWork(
                    _CENTER, _DIRECTION, set(_CONFIRMED), _CENTER, foundation_ready=True,
                ), dimension="overworld", server=None)
                put = world.place
                outside_placements = set()

                def place(item, pos=None, **kwargs):
                    x, _, z = block_cell(world.st["pos"])
                    if max(abs(x), abs(z)) > 2:
                        outside_placements.add(tuple(pos))
                    return put(item, pos, **kwargs)

                skill = BuildSpawnShelter()
                with (patch.object(spawn_shelter, "select_shelter_site", side_effect=AssertionError("new site")),
                      patch.object(world, "place", side_effect=place)):
                    drive(skill, ex, state)
                self.assertTrue(_MISSING & outside_placements)
                self.assertTrue(all(world.blocks[cell] == "cobblestone" for cell in _MISSING))
                self.assertIn((_PASSAGE[1], _PASSAGE[2]), world.walks)
                self.assertEqual(block_cell(state.pos), _PASSAGE[-1])
                self.assertEqual(skill.verify_done(state), "")
                if door:
                    self.assertFalse(world.open)
                else:
                    self.assertTrue(world._connected(_CENTER, _PASSAGE[-1]))

    def test_stationary_roof_misses_suspend_after_four_and_keep_the_partial_shell(self):
        world = _ExitWorld(obstacles=dict.fromkeys(_CONFIRMED, "cobblestone"))
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_shelter_work(ShelterWork(
            _CENTER, _DIRECTION, set(_CONFIRMED), _CENTER, foundation_ready=True,
        ), dimension="overworld", server=None)
        move_to = world.move_to

        def blocked_after_entry(*args, **kwargs):
            if (_PASSAGE[1], _PASSAGE[0]) in world.walks:
                raise ApiError("path_not_found")
            return move_to(*args, **kwargs)

        def attempt():
            with self.assertRaisesRegex(EnvBlocked, "roof_no_safe_stance"):
                yield from BuildSpawnShelter().run(ex, state)

        with patch.object(world, "move_to", side_effect=blocked_after_entry):
            steps = drive(attempt(), ex)
        misses = [s for s in steps if s.get("error_code") == "no_safe_stance"]
        self.assertEqual(len(misses), 4)
        self.assertEqual(block_cell(state.pos), _PASSAGE[0])
        self.assertTrue(world._connected(_PASSAGE[0], _PASSAGE[-1]))
        self.assertNotIn("place", ex.acts)
        work, = memo.shelter_works(dimension="overworld", server=None)
        self.assertEqual(work.confirmed, _CONFIRMED)
        self.assertIsNone(memo.get_camp(dimension="overworld"))
