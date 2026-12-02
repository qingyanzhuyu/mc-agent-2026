"""Mine exits and repeated wood stock dispatch after failed mine exits."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.loop.starter_skills import GatherWood
from mcagent.runtime import EnvBlocked
from mcagent.skills import nav
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_return import _climb_out_stairs, is_underground_in_mine
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

_WOOD_STOCK = "维持木料安全库存"
_CROSS = ((0, 0), (2, 0), (0, 2), (-2, 0), (0, -2))


class _BatchWorld(GridWorld):
    def get_blocks_batch(self, positions, **kwargs):
        return {cell: self.get_block(cell) for cell in positions}


class MineCeilingTests(unittest.TestCase):
    def test_high_overhang_with_open_side_is_not_a_mine(self):
        for world_cls in (GridWorld, _BatchWorld):
            for material in ("dirt", "stone"):
                for columns in (_CROSS[:1], _CROSS[:1] + _CROSS[2:]):
                    with self.subTest(world=world_cls.__name__, roof=material, columns=columns):
                        world = world_cls(pos=(0.5, 68, 0.5), blocks={(x, 70, z): material for x, z in columns})
                        ex, state = world.session()
                        self.assertFalse(is_underground_in_mine(ex, state))

    def test_high_cavern_has_a_natural_roof_out_to_twenty_blocks(self):
        for world_cls in (GridWorld, _BatchWorld):
            for side in ("stone", "oak_leaves"):
                with self.subTest(world=world_cls.__name__, side=side):
                    blocks = {(x - 1, 125, z - 1): "stone" for x, z in _CROSS}
                    blocks[-1, 125, -3] = side
                    ex, state = world_cls(pos=(-0.5, 105, -0.5), blocks=blocks).session()
                    self.assertEqual(is_underground_in_mine(ex, state), side == "stone")


class MineExitLedgeTests(unittest.TestCase):
    @staticmethod
    def _climb(world, target_y, *, max_steps=8):
        ex, state = world.session()
        result = []

        def climb():
            result.append((yield from _climb_out_stairs(ex, state, target_y=target_y, max_steps=max_steps)))

        return drive(climb(), ex), result[0]

    @staticmethod
    def _ledge_world():
        x, y, z = 25615, 80, 12789
        return GridWorld(pos=(x + 0.3, y, z + 0.8), items={"cobblestone": 4}, blocks={
            (x - 1, y - 1, z): "coal_ore",  # First placement overlaps the player.
            (x, y - 1, z + 1): "dirt",      # The nearest same-height landing.
            (x + 1, y, z + 1): "stone",     # Existing tread reachable from that landing.
        })

    def test_ledge_moves_to_solid_ground_before_climbing(self):
        world = self._ledge_world()

        _, escaped = self._climb(world, 83, max_steps=1)

        self.assertTrue(escaped)
        self.assertEqual([(op, args["pos"]) for op, args in world.calls], [
            ("move_to", [25615.5, 80.0, 12790.5]),
            ("move_to", [25616.5, 81.0, 12790.5]),
        ])

    def test_stalled_ledge_move_tries_other_directions(self):
        world = self._ledge_world()
        world.blocks[(25615, 79, 12788)] = "dirt"
        move_to = world.move_to
        short_moves = []

        def stall_level_move(*args, pos, **kwargs):
            if pos[1] == 80:
                short_moves.append(pos)
                raise ApiError("stalled", "ledge move did not change position")
            return move_to(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_level_move):
            steps, escaped = self._climb(world, 83)

        self.assertTrue(escaped)
        self.assertEqual(short_moves, [[25615.5, 80.0, 12790.5]])
        self.assertIn([25614, 80, 12789],
                      [s["pos"] for s in steps if s.get("error_code") == "step_up_overlap"])
        self.assertEqual(world.st["pos"], [25615.5, 81.0, 12788.5])

    def test_all_four_overlaps_exhaust_the_local_climb(self):
        floors = ((1, 79, 0), (-1, 79, 0), (0, 79, 1), (0, 79, -1))
        world = GridWorld(pos=(0.5, 80, 0.5), items={"cobblestone": 4},
                          blocks=dict.fromkeys((*floors, (0, 79, 0)), "stone"))

        # A single fixed AABB cannot overlap all four neighbors; inject each local rejection.
        with patch("mcagent.skills.mine_return.step_up_1x2", side_effect=nav.StepUpOverlap("blocked")):
            steps, escaped = self._climb(world, 83)

        self.assertIs(escaped, False)
        self.assertCountEqual([s["pos"] for s in steps
                               if s["op"] == "place" and s.get("error_code") == "step_up_overlap"],
                              [[x, y + 1, z] for x, y, z in floors])


class WoodStockFallbackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.now = 100.0
        self.world = GridWorld(pos=(15.5, 68, 0.5), items={"stone_pickaxe": 1})
        self.world.st["dimension"] = "overworld"
        _, self.state = self.world.session()
        self.planner = CampaignPlanner(strategy="rule", ledger=(), registry={"gather_wood": GatherWood},
                                       clock=lambda: self.now)

    def _choose(self, *, pos=None, dimension=None, **items):
        if pos is not None:
            self.world.st["pos"] = pos
        if dimension is not None:
            self.world.st["dimension"] = dimension
        self.world.items.update(items)
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        return self.planner.select(self.state, [])

    def _stock_skill(self):
        decision = self._choose()
        self.assertEqual(decision.reason, _WOOD_STOCK)
        return decision.skill

    def _block(self, skill, predicate, *, wake_on="cell_or_inventory_changed"):
        self.planner.record_environment_block(skill, EnvBlocked(
            "当前站位无可通行路线", missing_predicate=predicate,
            searched_volume="当前站位附近", wake_on=wake_on,
        ), self.state)

    def test_stock_fallback_requires_overworld(self):
        for dim in ("the_nether", "minecraft:the_end", ""):
            with self.subTest(dim=dim):
                self.assertNotEqual(self._choose(dimension=dim).reason, _WOOD_STOCK)
        self.assertEqual(self._choose(dimension="minecraft:overworld").reason, _WOOD_STOCK)

    def test_known_shaft_depth_blocks_stock_but_the_entrance_does_not(self):
        memo_for(self.state).set_mine_shaft([10, 73, 0], lowest_y=63, lowest_pos=[20, 63, 0])
        self.assertNotEqual(self._choose().reason, _WOOD_STOCK)
        self.assertEqual(self._choose(pos=(10.5, 73, 0.5)).reason, _WOOD_STOCK)

    def test_mine_exit_failure_survives_inventory_and_cell_wake(self):
        # An explicitly requested wood task can also discover that the mine exit is blocked.
        self._block(GatherWood(count=1), "mine_exit_route")
        self.assertNotEqual(self._choose(cobblestone=1).reason, _WOOD_STOCK)
        self.assertIsNone(self.planner.rules.environment_block("acq:wood"))
        self.now += 180
        self.assertNotEqual(self._choose(pos=(16.5, 69, 0.5), cobblestone=2).reason, _WOOD_STOCK)
        self.assertEqual(self._choose(pos=(16.5, 78, 0.5)).reason, _WOOD_STOCK)

    def test_two_stock_failures_back_off_across_inventory_and_chunk_wake(self):
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self.now += 20
        self._block(self._stock_skill(), "exposed_log", wake_on="chunk_moved")

        self.now += 89
        self.assertNotEqual(self._choose(pos=(16.5, 68, 0.5), cobblestone=1).reason, _WOOD_STOCK)
        self.assertIsNotNone(self.planner.rules.environment_block("acq:wood"))
        self.assertEqual(self._choose(pos=(39.5, 68, 0.5)).reason, _WOOD_STOCK)
        self.assertIsNone(self.planner.rules.environment_block("acq:wood"))

        # Once the regional block wakes, test the independent same-site retry timer.
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self.now += 89
        self.assertNotEqual(self._choose(cobblestone=2).reason, _WOOD_STOCK)
        self.now += 1
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self.assertNotEqual(self._choose(cobblestone=3).reason, _WOOD_STOCK)
        self.assertEqual(self._choose(pos=(56.5, 68, 0.5)).reason, _WOOD_STOCK)
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()  # Moving far enough resets the failure budget.
        self.planner.record_skill_outcome("gather_wood", ok=True)
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()  # Success breaks the streak.

    def test_toolless_recovery_is_not_subject_to_stock_backoff(self):
        for _ in range(2):
            self._stock_skill()
            self.planner.record_skill_outcome("gather_wood", ok=False)
        self.assertNotEqual(self._choose().reason, _WOOD_STOCK)
        self.assertEqual(self._choose(stone_pickaxe=0).reason, _WOOD_STOCK)

    def test_non_stock_outcomes_do_not_count_toward_the_streak(self):
        planner = RulePlanner(ledger=(), registry={"gather_wood": GatherWood}, clock=lambda: self.now)
        self.assertEqual(planner.choose(self.state).reason, _WOOD_STOCK)
        planner.record_skill_outcome("gather_wood", ok=False)
        planner.record_skill_outcome("gather_wood", ok=False)
        self.assertEqual(planner.choose(self.state).reason, _WOOD_STOCK)

    def test_async_replacement_of_stock_does_not_count_as_stock_failure(self):
        self._stock_skill()
        self.planner.record_skill_outcome("gather_wood", ok=False)
        replacement = GatherWood(count=1)
        with patch("mcagent.loop.strategy.poll_async_scheduler", return_value=PlanDecision(
            replacement, "llm", "补齐模型目标用料",
        )):
            self.assertIs(self._choose().skill, replacement)
        self.planner.record_skill_outcome("gather_wood", ok=False)
        self._stock_skill()
