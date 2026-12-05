"""C-1559：孤柱顶判断、逐格下挖脱困、拒绝把 move_to_recover 选回柱顶。"""
from __future__ import annotations

import math
import unittest

from mcagent.skills import nav, pillar_descent
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive

_AIR = {"air", "cave_air", "void_air"}


class PillarWorld(GridWorld):
    """GridWorld 只加一条重力支撑：挖掉脚下块后按下方实体方块重新落位。"""

    def __init__(self, blocks, pos=(0.5, 65.0, 0.5), items=None):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000, on_ground=True)

    def status(self, timeout: float = 10) -> dict:
        x, y, z = (math.floor(v) for v in self.st["pos"])
        for by in range(y, y - 96, -1):
            if self.blocks.get((x, by, z), "air") not in _AIR:
                self.st["pos"][1] = float(by + 1)
                self.st["on_ground"] = True
                break
        return super().status(timeout)


def pillar_blocks() -> dict:
    blocks = {(x, 58, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
    blocks.update({
        (0, 64, 0): "oak_planks",
        (0, 63, 0): "oak_planks",
        (0, 62, 0): "crafting_table",
        (0, 61, 0): "cobblestone",
        (0, 60, 0): "cobblestone",
        (0, 59, 0): "cobblestone",
    })
    return blocks


class PillarDescentTest(unittest.TestCase):
    def test_isolated_pillar_top_is_detected_and_dug(self):
        world = PillarWorld(pillar_blocks(), pos=(0.5, 65.0, 0.5))
        ex, state = world.session()

        info = pillar_descent.inspect_pillar_top(ex, state)
        self.assertIsNotNone(info)
        self.assertEqual(info.feet, (0, 65, 0))
        self.assertEqual(info.ground_y, 59)
        self.assertEqual(info.drop, 6)
        self.assertTrue(pillar_descent.is_isolated_pillar_top(ex, state))

        steps = drive(pillar_descent.escape_pillar_top(ex, state), ex)

        self.assertEqual(ex.acts, ["dig", "dig", "dig", "move_to"])
        self.assertEqual(ex.acts[0], "dig")
        self.assertEqual(steps[0]["op"], "dig")
        self.assertEqual(steps[0]["pos"], [0, 64, 0])
        self.assertEqual(world.items.get("crafting_table"), 1)
        self.assertEqual(world.items.get("oak_planks"), 2)
        self.assertEqual(block_cell(world.st["pos"])[1], 59)
        self.assertFalse(pillar_descent.is_isolated_pillar_top(ex, state))

    def test_solid_surroundings_are_not_a_pillar_top(self):
        blocks = {(x, 63, z): "dirt" for x in range(-2, 3) for z in range(-2, 3)}
        blocks[(0, 64, 0)] = "dirt"
        world = PillarWorld(blocks, pos=(0.5, 65.0, 0.5))
        ex, state = world.session()

        self.assertIsNone(pillar_descent.inspect_pillar_top(ex, state))
        self.assertFalse(pillar_descent.is_isolated_pillar_top(ex, state))
        self.assertEqual(drive(pillar_descent.escape_pillar_top(ex, state), ex), [])
        self.assertEqual(world.calls, [])

    def test_lava_under_the_next_cell_blocks_the_dig(self):
        blocks = pillar_blocks()
        blocks[(0, 63, 0)] = "lava"
        world = PillarWorld(blocks, pos=(0.5, 65.0, 0.5))
        ex, state = world.session()

        self.assertEqual(list(pillar_descent.escape_pillar_top(ex, state)), [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.calls, [])

    def test_move_to_recover_refuses_a_pillar_top(self):
        world = PillarWorld(pillar_blocks(), pos=(1.5, 59.0, 0.5))
        ex, state = world.session()

        steps = drive(nav._step_recover(ex, state, [0.5, 65.0, 0.5]), ex)

        self.assertEqual(steps, [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.calls, [])

    def test_move_to_recover_still_moves_to_normal_ground(self):
        world = PillarWorld(pillar_blocks(), pos=(1.5, 59.0, 0.5))
        ex, state = world.session()

        drive(nav._step_recover(ex, state, [1.5, 59.0, 1.5]), ex)

        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(world.calls[0][0], "move_to")



class PillarWiringTest(unittest.TestCase):
    """孤柱顶脱困必须从 ScoutIsland / BreakoutTerrain 真正被走到。"""

    def test_scout_island_descends_before_exploring(self):
        from mcagent.loop.starter_skills import ScoutIsland

        world = PillarWorld(pillar_blocks(), pos=(0.5, 65.0, 0.5))
        ex, state = world.session()

        drive(ScoutIsland(radius=12), ex, state)

        self.assertEqual(ex.acts[0], "dig")
        self.assertEqual(ex.acts, ["dig", "dig", "dig", "move_to"])
        self.assertEqual(block_cell(world.st["pos"])[1], 59)
        self.assertNotIn((0, 64, 0), world.blocks)

    def test_breakout_terrain_descends_pillar_top(self):
        from mcagent.skills.breakout import BreakoutTerrain

        world = PillarWorld(pillar_blocks(), pos=(0.5, 65.0, 0.5))
        ex, state = world.session()
        skill = BreakoutTerrain()

        drive(skill, ex, state)

        self.assertTrue(skill.unstuck)
        self.assertEqual(ex.acts[0], "dig")
        self.assertEqual(block_cell(world.st["pos"])[1], 59)

if __name__ == "__main__":
    unittest.main()
