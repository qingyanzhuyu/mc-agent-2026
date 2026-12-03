"""Offline regressions for bounded lost-pick recovery and safe dispatch handoff."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner
from mcagent.loop.starter_skills import GatherWood
from mcagent.runtime import EnvBlocked
from mcagent.skills import mine_return, recipes
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_mine_return_no_hand_rock import _ReturnWorld


class _CraftFaultWorld(_ReturnWorld):
    fault = None

    def craft(self, item, count=1, *, stop_on=None):
        if item == "stick" and self.fault:
            self.calls.append(("craft", {"item": item}))
            if self.fault == "window_timeout":
                raise ApiError("window_timeout", "slot update timed out")
            return {"crafted": item, "gained": 0}
        return super().craft(item, count, stop_on=stop_on)


class MineExitPickRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch.object(mine_return, "monotonic", return_value=100.0))
        self.enterContext(patch.object(recipes, "time", SimpleNamespace(monotonic=self.clock, sleep=lambda _: None)))

    def start(self, *, items=None, table=False, worn=False):
        blocks = {(x, y, z): "stone" for x in range(-2, 3) for y in range(58, 63) for z in range(-2, 3)}
        del blocks[0, 59, 0], blocks[0, 60, 0]
        if table:
            blocks[1, 59, 0] = "crafting_table"
        world = _CraftFaultWorld(blocks, items or {})
        if worn:
            world.items["wooden_pickaxe"] = 1
            world.held, world.remaining = "wooden_pickaxe", 1
        world.st["time_of_day"] = 1000
        ex, state = world.session()
        planner = CampaignPlanner(strategy="rule")
        if not worn:
            planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("缺镐"), state)
        return world, ex, state, planner

    def fail_recovery(self, ex, state, planner):
        skill = planner.select(state, []).skill
        self.assertEqual(skill.goal, "mine_exit:pickaxe")
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        planner.record_environment_block(skill, caught.exception, state)

    def test_empty_receipt_retries_at_twenty_seconds_and_clears_on_success(self):
        world, ex, state, planner = self.start(items={"oak_planks": 2, "cobblestone": 3}, table=True, worn=True)
        world.fault = "gained=0"
        with self.assertRaises(EnvBlocked) as caught:
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        planner.record_environment_block(GatherWood(count=1), caught.exception, state)
        self.fail_recovery(ex, state, planner)
        self.clock.return_value = 119.0
        idle = planner.select(state, [])
        self.assertIsNone(idle.skill)
        self.assertEqual(idle.cooldown_remaining_s, 1.0)
        self.assertEqual(state.count("stone_pickaxe"), 0)

        self.clock.return_value = 120.0
        world.fault = None
        retry = planner.select(state, []).skill
        self.assertEqual(retry.goal, "mine_exit:pickaxe")
        drive(retry, ex, state)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertNotIn(state, mine_return._PICK_WAITS)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.remaining, 1)

    def test_window_timeout_redispatches_without_bypassing_recipe_backoff(self):
        world, ex, state, planner = self.start(items={"oak_planks": 2, "cobblestone": 3}, table=True)
        world.fault = "window_timeout"
        self.fail_recovery(ex, state, planner)
        self.assertEqual(ex.acts, ["craft"])
        self.clock.return_value = 120.0
        world.fault = None
        self.fail_recovery(ex, state, planner)
        self.assertEqual(ex.acts, ["craft"], "the shared 30s recipe guard must still prevent sending /craft")

        self.clock.return_value = 140.0
        drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts, ["craft", "craft", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))

    def test_retreat_budget_exhaustion_requires_usable_pick_to_complete(self):
        for loadout in ("missing", "worn", "late_pick"):
            with self.subTest(loadout=loadout):
                self.clock.return_value = 100.0
                world, ex, state, _ = self.start(
                    items={"oak_planks": 2, "cobblestone": 3}, table=True, worn=loadout == "worn",
                )
                world.fault = "window_timeout"
                # A covered corridor offers a second retreat step, but the first uses up the budget.
                for x in (-1, -2):
                    del world.blocks[x, 59, 0], world.blocks[x, 60, 0]

                def retreat():
                    for step in mine_return.craft_mine_exit_pick(ex, state):
                        if step["op"] == "craft":
                            self.clock.return_value += 8.0
                        elif step["op"] == "move_to":
                            self.clock.return_value += 4.0
                            if loadout == "late_pick":
                                world.items["stone_pickaxe"] = 1
                        yield step

                if loadout == "late_pick":
                    drive(retreat(), ex, state)
                    self.assertEqual(state.count("stone_pickaxe"), 1)
                    self.assertFalse(mine_return.mine_exit_recovery_active(state))
                else:
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(retreat(), ex, state)
                    self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
                    self.assertEqual(state.count("stone_pickaxe"), 0)
                    self.assertFalse(mine_return.mine_exit_pick_request(state)[0])
                    self.assertEqual(mine_return.mine_exit_pick_backoff_remaining(state), 20.0)
                self.assertEqual(ex.acts, ["craft", "move_to"])
                self.assertEqual(state.pos, [-0.5, 59.0, 0.5])

    def test_third_failure_releases_wait_and_cools_only_that_cell(self):
        world, ex, state, planner = self.start(items={"oak_planks": 2, "cobblestone": 3}, table=True)
        world.fault = "gained=0"
        for now in (100.0, 120.0, 140.0):
            self.clock.return_value = now
            self.fail_recovery(ex, state, planner)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        self.assertNotIn(state, mine_return._PICK_WAITS)
        self.clock.return_value = 229.0
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("仍缺镐"), state)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        origin = state.st["pos"]
        state.set_status({**state.st, "pos": [1.5, 59.0, 0.5]})
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("新落点缺镐"), state)
        self.assertTrue(mine_return.mine_exit_recovery_active(state))
        state.set_status({**state.st, "pos": origin})
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        self.clock.return_value = 230.0
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("冷却已过"), state)
        self.assertTrue(mine_return.mine_exit_recovery_active(state))

    def test_no_material_releases_to_known_return_route_without_cutting_rock(self):
        world, ex, state, planner = self.start()
        self.fail_recovery(ex, state, planner)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        self.assertNotIn(state, mine_return._PICK_WAITS)
        self.assertEqual(ex.acts, [])

        entry = (6.5, 64.0, 0.5)
        world.blocks[6, 63, 0] = "grass_block"
        memo_for(state).set_mine_shaft([6, 64, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        mine_return.record_mine_trail(state, [entry, state.pos], scope=state.world_scope())
        next_skill = planner.select(state, []).skill
        self.assertEqual(next_skill.name, "return_to_surface")
        self.assertEqual(drive(next_skill, ex, state)[-1]["op"], "surface_confirmed")
        self.assertEqual(world.moves[0][0], entry)
        self.assertEqual(tuple(state.pos), entry)
        self.assertNotIn("dig", ex.acts)

    def test_same_cell_fallback_failure_does_not_rearm_recovery_or_repeat_scout(self):
        _, ex, state, planner = self.start()
        self.fail_recovery(ex, state, planner)
        scout = planner.select(state, []).skill
        self.assertEqual(scout.name, "scout_island")
        with self.assertRaises(EnvBlocked) as caught:
            drive(scout, ex, state)
        planner.record_environment_block(scout, caught.exception, state)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        next_skill = planner.select(state, []).skill
        self.assertNotEqual(getattr(next_skill, "name", None), "scout_island")
        self.assertNotEqual(getattr(next_skill, "goal", None), "mine_exit:pickaxe")

    def test_recovery_still_expires_after_forty_five_seconds_without_dispatch(self):
        world, _, state, planner = self.start()
        world.st["on_ground"] = False
        state.set_status(world.status())
        self.clock.return_value = 144.0
        self.assertTrue(mine_return.mine_exit_recovery_active(state))
        self.assertIsNone(planner.rules.choose_urgent_survival_or_safe_mode(state))
        self.clock.return_value = 145.0
        self.assertFalse(mine_return.mine_exit_recovery_active(state, prune=False))
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        self.assertNotIn(state, mine_return._PICK_WAITS)

    def test_new_safe_cell_gets_its_own_no_progress_window(self):
        world, _, state, _ = self.start()
        self.clock.return_value = 144.0
        world.st["pos"] = [1.5, 59.0, 0.5]
        state.set_status(world.status())
        self.assertTrue(mine_return.mine_exit_recovery_active(state))
        self.clock.return_value = 188.0
        self.assertTrue(mine_return.mine_exit_recovery_active(state))
        self.clock.return_value = 189.0
        self.assertFalse(mine_return.mine_exit_recovery_active(state))

    def test_released_recovery_does_not_enable_unarmed_rock_cutting(self):
        world, ex, state, planner = self.start()
        self.fail_recovery(ex, state, planner)
        with self.assertRaises(EnvBlocked):
            drive(mine_return.return_to_surface_from_mine(ex, state), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(world.hand_rock)


if __name__ == "__main__":
    unittest.main()
