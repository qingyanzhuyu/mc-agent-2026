"""C-1496：smelt_iron 站在浅水里时先登上干岸，而不是每拍抛一次安全中断。

实局 ep-000956：挖穿含水铁矿后脚格变成水（`in_water=True, on_ground=True`），
`_furnace` 只在 `on_ground is not True` 时复核干燥落脚，于是把水坑当成临时炉站位；
`check_stance` 立刻判 `_dry_furnace_stance` 为假，抛 `SmeltSafetyInterrupted`（安全中断、
不计失败、不写冷却），规则层原样再派，8940 次空转。
"""
from __future__ import annotations

import unittest
from itertools import product
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills.iron import SmeltIron, SmeltSafetyInterrupted, reset_iron_memo
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.world_memo import reset_all_world_memos
from tests.test_iron import view
from tests.test_iron import IronWorld as _IronWorld


class WetSmeltStanceWorld(_IronWorld):
    """一格深的矿坑积水：脚格是水，旁边（可选）有一块可站立的干地。

    `move_to` 按目标脚格的方块名重算 `in_water`，只模拟"离开水块就不再涉水"这条
    已由实局证实的语义，不猜服务端物理。
    """

    def __init__(self, *, dry_bank: bool = True):
        # Keep the scripted room under the 500-block find_blocks cap so the shore cells are observed.
        room = dict.fromkeys(product(range(-3, 4), range(38, 44), range(-3, 4)), "bedrock")
        room.update({(0, 39, 0): "stone", (0, 40, 0): "water", (0, 41, 0): "air"})
        if dry_bank:
            room.update({
                (1, 39, 0): "stone", (1, 40, 0): "air", (1, 41, 0): "air",
                (2, 39, 0): "stone", (2, 40, 0): "air", (2, 41, 0): "air",
            })
        super().__init__(items={"raw_iron": 1, "coal": 1, "furnace": 1, "stone_pickaxe": 1},
                         blocks=room, views=[view(), view(output=1), view()])
        self.st.update(pos=[0.5, 40.0, 0.5], dimension="overworld", in_water=True)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        result = super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)
        feet = self.blocks.get(block_cell(self.st["pos"]))
        self.st["in_water"] = feet in ("water", "flowing_water")
        return result


class WetSmeltStanceTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_iron_memo()
        reset_all_voxel_caches()
        reset_all_world_memos()
        self.addCleanup(reset_iron_memo)
        self.addCleanup(reset_all_voxel_caches)
        self.addCleanup(reset_all_world_memos)
        sleep_patch = patch("mcagent.skills.iron.time.sleep")
        sleep_patch.start()
        self.addCleanup(sleep_patch.stop)

    def run_skill(self, world):
        ex, state = world.session()
        return drive(SmeltIron(count=1, async_lease=False), ex, state), ex, state

    def test_wet_stance_steps_onto_dry_bank_before_placing_the_furnace(self) -> None:
        world = WetSmeltStanceWorld()
        _, ex, state = self.run_skill(world)

        self.assertEqual(ex.acts[0], "move_to")
        self.assertEqual([args["pos"] for op, args in world.calls if op == "move_to"], [[1.5, 40.0, 0.5]])
        self.assertEqual(block_cell(state.pos), (1, 40, 0))
        self.assertIn("place", ex.acts)
        self.assertLess(ex.acts.index("move_to"), ex.acts.index("place"))
        self.assertEqual(state.count("iron_ingot"), 1)

    def test_wet_stance_without_a_dry_bank_blocks_instead_of_safety_interrupting(self) -> None:
        world = WetSmeltStanceWorld(dry_bank=False)
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assertNotIsInstance(caught.exception, SmeltSafetyInterrupted)
        self.assertEqual(caught.exception.missing_predicate, "dry_ground")
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertIn("临时熔炉站位在浅水中", str(caught.exception))
        self.assertEqual(ex.acts, [])


if __name__ == "__main__":
    unittest.main()
