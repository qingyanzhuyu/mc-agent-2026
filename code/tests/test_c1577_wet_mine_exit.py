"""C-1577: 封口矿道回程脚下只有一格浅水时必须能涉水出坑，且自家浇铸不选回程格。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.runtime import Replan
from mcagent.skills import nether_mining
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_shelter import open_mine_shelter, seal_mine
from mcagent.skills.testing import GridWorld, drive
from test_underground_night import MineWorld, actions


class WetMineExitTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    @staticmethod
    def _sealed_with_trail_wading(floor: str):
        world = MineWorld(cobble=10)
        ex, state = world.underground_session()
        drive(seal_mine(ex, state, state.st), ex)
        info = state.get_sealed_shelter()
        root = tuple(info["pos"])
        trail = (root[0], root[1], root[2] + 1)
        deep = (root[0], root[1], root[2] + 2)
        for cell in (trail, deep):
            world.blocks[cell] = "air"
            world.blocks[(cell[0], cell[1] + 1, cell[2])] = "air"
        info["mine_cells"] = {**info["mine_cells"], deep: trail, trail: root}
        state.set_sealed_shelter(info)
        world.blocks[trail] = floor
        world.st["pos"] = [deep[0] + 0.5, float(deep[1]), deep[2] + 0.5]
        world.st.update(is_day=True, time_of_day=0)
        state.refresh_status(world, max_age_s=0)
        return world, ex, state, trail, deep

    def test_one_block_water_on_return_path_is_waded_at_dawn(self):
        world, ex, state, trail, _deep = self._sealed_with_trail_wading("water")
        drive(open_mine_shelter(ex, state, state.get_sealed_shelter()), ex)
        moves = [pos for kind, pos in actions(world) if kind == "move_to"]
        self.assertIn((trail[0] + 0.5, float(trail[1]), trail[2] + 0.5), moves)
        self.assertEqual(moves[-1], (0.5, float(state.st["pos"][1]), 0.5))
        self.assertIsNone(state.get_sealed_shelter())

    def test_lava_on_return_path_still_refuses_the_route(self):
        world, ex, state, _trail, _deep = self._sealed_with_trail_wading("lava")
        with self.assertRaisesRegex(Replan, "回封口矿道的原路不再干燥可站"):
            drive(open_mine_shelter(ex, state, state.get_sealed_shelter()), ex)
        self.assertNotIn("move_to", [kind for kind, _ in actions(world)])

    def test_obsidian_pour_skips_recorded_spine_cells(self):
        source = (1, 10, 0)
        spine = (0, 10, -1)
        other = (0, 10, 1)
        blocks = {(0, 9, -1): "stone", (0, 9, 1): "stone", (0, 9, 0): "stone",
                  (1, 9, 0): "stone", (1, 10, 0): "lava", (0, 10, 0): "air",
                  (0, 11, -1): "air", (0, 11, 1): "air", (0, 11, 0): "air"}
        world = GridWorld(pos=(0.5, 10.0, 0.5), blocks=blocks)
        ex, state = world.session()
        with patch.object(nether_mining, "_cast_water_cells", return_value=[spine, other]), \
                patch.object(nether_mining, "_can_pour", return_value=True):
            self.assertEqual(nether_mining._mine_pour_cell(ex, state.st, source), spine)
            self.assertEqual(
                nether_mining._mine_pour_cell(ex, state.st, source, protected={spine}), other,
            )


if __name__ == "__main__":
    unittest.main()
