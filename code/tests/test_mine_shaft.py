"""矿井水平步进的离线回归。"""
from __future__ import annotations

import math
import unittest

from mcagent.skills.mine_shaft import horizontal_step
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive


class MineShaftTests(unittest.TestCase):
    def test_horizontal_step_enters_each_newly_cut_cell(self):
        ranges = []

        class NearStoppingWorld(GridWorld):
            def move_to(self, *args, rng=1, pos=None, **kwargs):
                ranges.append(rng)
                # API §4.1：宽松移动在距离内可原地返回成功，即使还在上一格。
                dist = math.dist(self.st["pos"], pos)
                if rng >= 1 and dist <= rng:
                    return {"pos": list(self.st["pos"]), "dist": dist}
                return super().move_to(*args, rng=rng, pos=pos, **kwargs)

        blocks = {
            (x, y, z): "stone"
            for x in range(25599, 25604)
            for y in range(15, 19)
            for z in range(25592, 25595)
        }
        del blocks[25602, 16, 25593], blocks[25602, 17, 25593]
        world = NearStoppingWorld(pos=(25602.3, 16, 25593.5), blocks=blocks, items={"stone_pickaxe": 1})
        ex, state = world.session()

        for target in ((25601, 16, 25593), (25600, 16, 25593)):
            steps = drive(horizontal_step(ex, state, target), ex)
            self.assertEqual(block_cell(world.status()["pos"]), target)
            self.assertEqual([s["op"] for s in steps if s["op"] != "equip"], ["dig", "dig", "move_to"])
        self.assertEqual(len(ranges), 2)
        self.assertTrue(all(rng <= 0.3 for rng in ranges), ranges)
