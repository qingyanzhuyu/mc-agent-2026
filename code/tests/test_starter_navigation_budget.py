"""Offline regression coverage for starter movement and the first T1 iron batch."""
import unittest
from unittest.mock import Mock

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals, resolve_active_goals
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import GatherWood, MineStone, ScoutIsland, reset_world_memo
from mcagent.runtime import State
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class MoveFailureWorld(RichGridWorld):
    def __init__(self, blocks, *, failed_pos, error_code, items=None, arrive_short=False):
        super().__init__(blocks=blocks, items=items)
        self.failed_pos = failed_pos
        self.error_code = error_code
        self.arrive_short = arrive_short
        self.moves = []

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        self.moves.append((tuple(pos), timeout))
        if tuple(pos) == self.failed_pos:
            if self.error_code == "read_timeout":
                raise ApiError("network", "injected read timeout") from ReadTimeout()
            raise ApiError(self.error_code, "injected movement failure")
        if self.arrive_short:
            pos = [pos[0] - 1.5, pos[1], pos[2] + 0.5]
        return super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)


class StarterNavigationTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_resource_move_failure_skips_cell_across_skill_instances_until_expiry(self):
        for skill, block, output, error in (
            (GatherWood, "oak_log", "oak_log", "path_not_found"),
            (MineStone, "stone", "cobblestone", "read_timeout"),
        ):
            with self.subTest(skill=skill.name):
                bad, near, other = (6, 64, 0), (9, 64, 2), (12, 64, 2)
                world = MoveFailureWorld(
                    {pos: block for pos in (bad, near, other)},
                    failed_pos=bad, error_code=error, arrive_short=True,
                    items={"stone_pickaxe": 1} if skill is MineStone else None,
                )
                ex, state = world.session()
                clock = voxel_cache_for(state)._clock = Mock(return_value=100.0)
                memo_for(state)._clock = clock
                drive(skill(count=1), ex, state)
                self.assertEqual(world.moves, [(bad, 12.0), (near, 12.0)])
                self.assertEqual(state.count(output), 1)
                if error == "read_timeout":
                    self.assertEqual([op for op, _ in world.calls if op in ("stop", "move_to")],
                                     ["stop", "move_to"])

                clock.return_value = 219.0
                world.st["pos"] = [0.5, 64.0, 1.5]  # different stance, same session
                drive(skill(count=1), ex, state)
                self.assertEqual(world.moves[-1], (other, 12.0))
                self.assertEqual(len(world.moves), 3)
                self.assertEqual(state.count(output), 2)

                clock.return_value = 220.0
                world.st["pos"] = [0.5, 64.0, 0.5]
                world.failed_pos = None
                drive(skill(count=1), ex, state)
                self.assertEqual(world.moves[-1], (bad, 12.0))
                self.assertEqual(state.count(output), 3)

    def test_scout_tries_nearest_alternative_and_skips_failed_anchor_cluster(self):
        far, sibling, near, middle = (20, 63, 0), (19, 63, 0), (6, 63, 0), (12, 63, 0)
        bad_dest = (20.5, 64, 0.5)
        world = MoveFailureWorld(
            {pos: "grass_block" for pos in (far, sibling, near, middle)},
            failed_pos=bad_dest, error_code="stalled",
        )
        ex, state = world.session()
        voxel_cache_for(state)._clock = Mock(return_value=100.0)
        drive(ScoutIsland(radius=24), ex, state)
        self.assertEqual(world.moves, [(bad_dest, 12.0), ((6.5, 64, 0.5), 12.0)])

        world.st["pos"] = [0.5, 64.0, 0.5]
        del world.blocks[near]
        drive(ScoutIsland(radius=24), ex, state)
        self.assertEqual(world.moves[2:], [((12.5, 64, 0.5), 12.0)])


class T1IronBudgetTests(unittest.TestCase):
    def test_daytime_planting_ranks_ahead_of_iron_when_both_are_ready(self):
        state = State()
        state.set_status({"ready": True, "alive": True, "health": 20, "pos": [0.5, 64, 0.5]})
        active = resolve_active_goals()
        inventory = {"oak_log": 4}
        state.set_inventory({"items": [{"name": "oak_log", "count": 4, "slot": 0}]})
        self.assertEqual(rank_actionable_goals(state, active, is_day=True)[0].step_goal.id, "plant_seed")

        inventory.update(stone_pickaxe=1, furnace=1)
        state.set_inventory({"items": [
            {"name": item, "count": n, "slot": i}
            for i, (item, n) in enumerate(inventory.items())
        ]})
        day = rank_actionable_goals(state, active, is_day=True)
        self.assertEqual(day[0].step_goal.id, "plant_seed")
        night = rank_actionable_goals(state, active, is_day=False)
        ids = [step.step_goal.id for step in night]
        self.assertLess(ids.index("smelt_iron"), ids.index("plant_seed"))

    def test_first_smelting_dispatch_covers_all_three_iron_recipes(self):
        state = State()
        state.set_status({"ready": True, "alive": True, "health": 20, "pos": [0.5, 64, 0.5]})
        state.set_inventory({"items": [
            {"name": "stone_pickaxe", "count": 1, "slot": 0},
            {"name": "furnace", "count": 1, "slot": 1},
        ]})
        skill, _ = RulePlanner(target_goal="smelt_iron").expand_objective_skill(state)
        self.assertEqual(skill.name, "smelt_iron")
        # These consume three ingots for the pickaxe, four for boots, and three for the bucket.
        self.assertEqual(skill.args["count"], 3 + 4 + 3)
        self.assertEqual(GOAL_MAP["smelt_iron"].budget_s, 270.0)
