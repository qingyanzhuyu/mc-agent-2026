import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mcagent.runtime import State
from mcagent.skills.diamond import _mining_safety_block, _remember_covered_diamond_descent
from mcagent.skills.mine_return import is_in_known_mine
from mcagent.skills.world_memo import memo_for


class CoveredCheckpointTests(unittest.TestCase):
    def state_at(self, y):
        state = State()
        state.set_status(dict(pos=[0.5, y, 0.5], dimension="overworld", ready=True,
                              alive=True, is_day=False, on_ground=True, health=12, food=18))
        memo_for(state).set_spawn((0, 72, 0))
        return state

    def test_unrecorded_night_tread_only_opens_deep_covered_dispatch(self):
        for y, allowed in ((-19, True), (16, True), (17, False), (60, False)):
            with self.subTest(y=y):
                state = self.state_at(y)
                self.assertFalse(is_in_known_mine(state, state.pos, require_record=True))
                self.assertEqual(not _mining_safety_block(state, state.st, covered=True), allowed)
                self.assertTrue(_mining_safety_block(state, state.st))

    def test_walked_extension_survives_checkpoint(self):
        state = self.state_at(-19)
        memo = memo_for(state)
        shaft = [(x, 64 - x, 0) for x in range(68)]
        memo.set_mine_shaft(shaft[0], lowest_pos=shaft[-1], heading=(1, 0), route=shaft)
        route = [shaft[-1], *((67, -3 - z, z) for z in range(1, 17))]
        _remember_covered_diamond_descent(SimpleNamespace(_preempt_epoch=0), state, route,
                                           shelter=None, scope=state.world_scope(), epoch=0)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "memo.json"
            memo.save_checkpoint(file)
            restarted = self.state_at(-19)
            memo_for(restarted).load_checkpoint(file)
            self.assertTrue(is_in_known_mine(restarted, route[-1], require_record=True))
            self.assertEqual(memo_for(restarted).get_mine_shaft()["lowest_pos"], list(route[-1]))
