"""出生点落脚面与垂直避难所封顶物资回归。"""
from __future__ import annotations

from math import floor
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_night_shelter_and_speed import _ShelterGridWorld, _flat_terrain


class _DelayedDropWorld(_ShelterGridWorld):
    """首格挖掉但未即时拾取；可在后续读包时补到掉落。"""

    def __init__(self, *, first_drop_after: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self.first_drop_after = first_drop_after
        self.pending_reads: int | None = None
        self.first_dig = True

    def dig(self, pos, collect=True, *, stop_on=None):
        if self.first_dig:
            self.first_dig = False
            res = super().dig(pos, collect=False, stop_on=stop_on)
            self.pending_reads = self.first_drop_after
            return {**res, "gained": {}}
        return super().dig(pos, collect=collect, stop_on=stop_on)

    def inventory(self, timeout=10):
        if self.pending_reads == 0:
            self.items["dirt"] = self.items.get("dirt", 0) + 1
            self.pending_reads = None
        elif self.pending_reads is not None:
            self.pending_reads -= 1
        return super().inventory(timeout=timeout)


class NightShelterSpawnPitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))

    def _run(self, world, *, spawn=(0, 64, 0)):
        ex, state = world.session()
        memo_for(state).set_spawn(spawn)
        return drive(NightShelter(max_wait_s=5, poll_interval_s=0.0), ex, state)

    def test_moves_out_of_spawn_radius_before_either_vertical_plan(self):
        for pos, y3, depth in (((0.5, 64, 0.5), "dirt", 3), ((2.5, 64, -1.5), "stone", 2)):
            with self.subTest(pos=pos, y3=y3):
                # Leave a full buried shell past the farthest candidate inside the probe radius.
                world = _ShelterGridWorld(blocks=_flat_terrain(y3_block=y3, radius=6), pos=pos, items={"dirt": 2})
                steps = self._run(world)
                op, move = world.calls[0]
                self.assertEqual(op, "move_to")
                x, _, z = move["pos"]
                self.assertIn(max(abs(x - pos[0]), abs(z - pos[2])), (3, 4))
                self.assertGreater(max(abs(floor(x)), abs(floor(z))), 2)
                self.assertEqual([s["pos"] for s in steps if s["op"] == "dig"][:depth],
                                 [[floor(x), y, floor(z)] for y in range(63, 63 - depth, -1)])
                self.assertEqual(sum(s["op"] == "place" for s in steps), 2 if depth == 2 else 1)
                self.assertEqual(world.blocks[(0, 63, 0)], "grass_block")
                self.assertEqual(world.blocks[(floor(pos[0]), 63, floor(pos[2]))], "grass_block")

    def test_prefers_hillside_alcove_at_spawn(self):
        terrain = _flat_terrain()
        for x in (1, 2, 3):
            for y in (64, 65, 66):
                for z in (-1, 0, 1):
                    terrain[(x, y, z)] = "dirt"
        world = _ShelterGridWorld(blocks=terrain, items={"dirt": 2})
        steps = self._run(world)
        self.assertEqual(world.calls[0], ("dig", {"pos": [1, 64, 0]}))
        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [[1, 64, 0], [1, 65, 0]])
        self.assertEqual(world.blocks[(0, 63, 0)], "grass_block")

    def test_lower_alcove_cannot_dig_out_spawn_footing(self):
        terrain = {(x, y - 1, z): name for (x, y, z), name in _flat_terrain().items()}
        terrain[(0, 63, 0)] = "dirt"
        for z in (-1, -2):
            for x in (-1, 0, 1):
                for y in (63, 64, 65):
                    terrain[(x, y, z)] = "dirt"
        world = _ShelterGridWorld(blocks=terrain, pos=(0.5, 63, 1.5), items={"dirt": 4})
        self._run(world)
        self.assertNotIn(("dig", {"pos": [0, 63, 0]}), world.calls)
        self.assertEqual(world.blocks[(0, 63, 0)], "dirt")

    def test_does_not_relocate_across_unsafe_ground(self):
        terrain = _flat_terrain()
        terrain[(2, 65, 0)] = "dirt"  # 通道中途撞头；终点本身仍然安全。
        for x, z in ((-2, 0), (0, 2), (0, -2)):
            terrain[(x, 63, z)] = "lava"
        world = _ShelterGridWorld(blocks=terrain, items={"dirt": 4})
        with self.assertRaises(EnvBlocked):
            self._run(world)
        self.assertEqual(world.calls, [])

    def test_move_receipt_without_arrival_does_not_allow_digging(self):
        world = _ShelterGridWorld(blocks=_flat_terrain(), items={"dirt": 4})
        with patch.object(world, "move_to", side_effect=lambda *args, pos, **kwargs: {"pos": pos}) as move:
            with self.assertRaises(Replan):
                self._run(world)
        move.assert_called_once()
        self.assertEqual(world.calls, [])  # 替身只接收 move_to，不能再发 dig。

    def test_no_usable_first_drop_stops_at_one_block_and_retreats(self):
        for y3, items in (("dirt", {}), ("stone", {"sand": 4})):
            with self.subTest(y3=y3, items=items):
                world = _DelayedDropWorld(blocks=_flat_terrain(y3_block=y3), items=items)
                with patch("mcagent.skills.night_shelter.time.sleep"), self.assertRaisesRegex(Replan, "首格"):
                    self._run(world, spawn=(20, 64, 20))
                self.assertEqual([a["pos"] for op, a in world.calls if op == "dig"], [[0, 63, 0]])
                self.assertEqual(world.blocks[(0, 62, 0)], "dirt")
                x, y, z = world.st["pos"]
                self.assertEqual(y, 64)
                self.assertEqual(abs(floor(x)) + abs(floor(z)), 1)

    def test_late_first_drop_allows_digging_and_sealing(self):
        world = _DelayedDropWorld(blocks=_flat_terrain(), first_drop_after=1)
        with patch("mcagent.skills.night_shelter.time.sleep"):
            steps = self._run(world, spawn=(20, 64, 20))
        self.assertEqual([s["pos"] for s in steps if s["op"] == "dig"][:3],
                         [[0, 63, 0], [0, 62, 0], [0, 61, 0]])
        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [[0, 63, 0]])

    def test_final_refresh_before_missing_cap_observes_late_pickup(self):
        class LateSecondDropWorld(_DelayedDropWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                return super().dig(pos, collect and pos != [0, 62, 0], stop_on=stop_on)

            def place(self, item, pos=None, *, stop_on=None):
                res = super().place(item, pos=pos, stop_on=stop_on)
                if pos == [1, 64, 0]:
                    self.pending_reads = 1  # 放锚点后的首次读包仍空，再读时第二块到包。
                return res

        world = LateSecondDropWorld(blocks=_flat_terrain(y3_block="stone"), first_drop_after=0)
        steps = self._run(world, spawn=(20, 64, 20))
        self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [[1, 64, 0], [0, 64, 0]])

    def test_dawn_reroute_cannot_dig_out_spawn_footing(self):
        class DawnThreatWorld(_ShelterGridWorld):
            def place(self, item, pos=None, *, stop_on=None):
                res = super().place(item, pos=pos, stop_on=stop_on)
                if pos == [3, 63, 0]:
                    self.set_dawn(23900, ("spider", 14))
                return res

        terrain = _flat_terrain()
        terrain[(6, 63, 0)] = "grass_block"  # 原出口向东；遇敌后优先考虑向西。
        terrain[(0, 64, 0)] = "dirt"         # 向西的最后一阶会挖掉高一格的出生点落脚面。
        world = DawnThreatWorld(blocks=terrain, pos=(3.5, 64, 0.5), items={"dirt": 2})
        self._run(world, spawn=(0, 65, 0))
        self.assertNotIn(("dig", {"pos": [0, 64, 0]}), world.calls)
        self.assertEqual(world.blocks[(0, 64, 0)], "dirt")
        x, y, z = world.st["pos"]
        self.assertEqual((floor(x), y, abs(floor(z))), (3, 64, 3))
