"""C-1555：新号开局不能被「残血无粮空等封口」或地表误判「返表失镐」锁死。"""
import unittest
from unittest.mock import patch

from mcagent.loop import hunger_guard, night_prep, opening_window
from mcagent.loop.hunger_guard import choose_hunger_guard
from mcagent.loop.night_prep import choose_critical_food
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import GatherWood, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make, mine_return
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_loop_soak import RichGridWorld
from test_mine_return_no_hand_rock import _ReturnWorld, _step_blocks
from test_sprint1_survival_food import FoodWorld


def _run(flow, ex, state):
    result = None

    def capture():
        nonlocal result
        result = yield from flow

    drive(capture(), ex, state)
    return result


class HungerGuardUnblockTests(unittest.TestCase):
    def planner(self, world):
        return RulePlanner(clock=lambda: 0.0, station_client=world)

    def test_daytime_low_hp_no_food_and_no_hostiles_never_idles_in_place(self):
        world = FoodWorld(items={"stone_pickaxe": 1, "stone_axe": 1}, health=5, food=8)
        _, state = world.session()
        rules = self.planner(world)
        with (
            patch.object(hunger_guard, "choose_carried_food", return_value=None),
            patch.object(RulePlanner, "_try_make", return_value=None),
            patch.object(RulePlanner, "_ready_restricted_work", return_value=None),
        ):
            decision = choose_hunger_guard(rules, state, st=state.snapshot(), shelter=None)
        self.assertIsNone(decision, getattr(decision, "reason", ""))
        planned = rules.choose(state)
        self.assertIsNotNone(planned.skill, planned.reason)
        self.assertIn(planned.skill.name, ("gather_food", "gather_wood"), planned.reason)

    def test_second_cover_failure_stops_the_food_recheck_wait(self):
        world = FoodWorld(
            items={"stone_pickaxe": 1}, health=5, food=8,
            entities=[{"name": "zombie", "id": 7, "pos": [13.5, 64.0, 0.5]}],
        )
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 13.0, "pos": [13.5, 64.0, 0.5], "id": 7}
        _, state = world.session()
        rules = self.planner(world)
        with (
            patch.object(hunger_guard, "choose_carried_food", return_value=None),
            patch.object(hunger_guard, "_cover_skill", return_value=None),
            patch.object(RulePlanner, "_try_make", return_value=None),
            patch.object(RulePlanner, "_ready_restricted_work", return_value=None),
        ):
            first = choose_hunger_guard(rules, state, st=state.snapshot(), shelter=None)
            second = choose_hunger_guard(rules, state, st=state.snapshot(), shelter=None)
        self.assertIsNotNone(first, "第一次封口失败仍应短等一次")
        self.assertEqual(first.skill, None)
        self.assertIn("残血无粮", first.reason)
        self.assertIsNone(second, "封口连续不可行后必须交回砍树/做工具，不再空等")

    def test_blocked_food_search_dispatches_opening_work_instead_of_the_food_recheck_idle(self):
        world = FoodWorld(items={"oak_log": 4, "cobblestone": 3, "stick": 2}, health=5, food=8)
        _, state = world.session()
        with (
            patch.object(night_prep, "choose_day_food", return_value=None),
            patch.object(night_prep, "choose_food_prep", return_value=None),
            patch.object(night_prep, "choose_food_scout", return_value=None),
            patch.object(night_prep, "choose_food_survey", return_value=None),
            patch("mcagent.loop.policy._night_shelter_reason", return_value=None),
            patch.object(night_prep, "_choose_food_water_surface", return_value=None),
        ):
            decision = choose_critical_food(self.planner(world), state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertIn(decision.skill.name, ("gather_wood", "craft_gear"), decision.reason)


class SurfaceMineExitGateTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def hill_world(self, *, at: float = 93.0):
        blocks = {(0, 92, 0): "stone", (1, 92, 0): "stone", (-1, 92, 0): "stone",
                  (0, 92, 1): "stone", (0, 92, -1): "stone"}
        world = _ReturnWorld(blocks, {"oak_log": 2})
        world.st["pos"] = [0.5, at, 0.5]
        world.st["dimension"] = "overworld"
        world.st["time_of_day"] = 1000
        return world

    def test_surface_hill_without_descent_never_raises_the_lost_pick_block(self):
        world = self.hill_world(at=99.0)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 93, 0], dimension="overworld")
        state.set_status(world.status())
        self.assertFalse(mine_return.recorded_mine_descent(state))
        self.assertIs(mine_return.surface_depth(state, state.st["pos"]), False)
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))
        with self.assertRaises(Replan) as raised:
            mine_return._blocked_climb_pick(ex, state, "无足够木料造镐")
        self.assertNotIsInstance(raised.exception, EnvBlocked)
        self.assertIn("返表补镐不适用", str(raised.exception))
        self.assertTrue(_run(mine_return.return_to_surface_from_mine(ex, state), ex, state))
        self.assertNotIn("dig", ex.acts)

    def test_surface_lost_pick_wait_is_cleared_instead_of_poisoning_the_cell(self):
        world = self.hill_world(at=100.0)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 93, 0], dimension="overworld")
        state.set_status(world.status())
        planner = RulePlanner()
        planner.record_environment_block(GatherWood(count=1), mine_return._blocked_without_pick("无木料"), state)
        self.assertTrue(mine_return.mine_exit_recovery_active(state, prune=False))
        drive(mine_return.craft_mine_exit_pick(ex, state), ex, state)
        self.assertFalse(mine_return.mine_exit_recovery_active(state))
        self.assertNotIn("dig", ex.acts)

    def test_recorded_shaft_still_blocks_bare_hand_rock_underground(self):
        world = _ReturnWorld(_step_blocks("stone"), {})
        ex, state = world.session()
        memo_for(state).set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=[0, 59, 0])
        self.assertTrue(mine_return.recorded_mine_descent(state))
        self.assertTrue(mine_return.mine_exit_block_applies(ex, state))
        with self.assertRaises(EnvBlocked) as raised:
            raise mine_return._blocked_climb_pick(ex, state, "无足够木料造镐")
        self.assertEqual(raised.exception.missing_predicate, "mine_exit_pickaxe")

    def test_new_account_can_chop_logs_bare_handed(self):
        blocks = {(0, 63, 0): "dirt", (2, 63, 0): "dirt",
                  (2, 64, 0): "oak_log", (2, 65, 0): "oak_log"}
        world = RichGridWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={})
        world.st.update(dimension="overworld", time_of_day=1000, nearest_hostile=None)
        ex, state = world.session()
        self.assertFalse(mine_return.mine_exit_block_applies(ex, state))
        skill = make("gather_wood", {"count": 1})
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertGreaterEqual(state.count("oak_log"), 1)
        self.assertIn("dig", ex.acts)


class OpeningNightWoodTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def night_world(self):
        blocks = {(0, 63, 0): "dirt", (2, 63, 0): "dirt", (2, 64, 0): "oak_log", (2, 65, 0): "oak_log"}
        world = RichGridWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={})
        world.st.update(dimension="overworld", is_day=False, time_of_day=16000, nearest_hostile=None)
        return world

    def test_failed_first_night_wood_gets_one_more_try_inside_the_opening_window(self):
        world = self.night_world()
        ex, state = world.session()
        clock = [1000.0]
        with patch.object(opening_window, "monotonic", side_effect=lambda: clock[0]):
            rules = RulePlanner()
            self.assertIsNone(rules._choose_night_starter(state, allow_wood=False, st=state.snapshot()))
            opening_window.record_night_wood_attempt(state)
            clock[0] += opening_window.RETRY_GAP_S + 1.0
            retry = rules._choose_night_starter(state, allow_wood=False, st=state.snapshot())
        self.assertIsNotNone(retry, "开局 10 分钟内第一次夜间补木失败后应允许再砍一次")
        self.assertEqual(retry.skill.name, "gather_wood")
        self.assertTrue(retry.skill.args["night_start"])
        self.assertEqual(retry.skill.args["count"], opening_window.OPENING_LOGS)

    def test_retry_keeps_the_sixteen_block_hostile_clearance(self):
        world = self.night_world()
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 10.0, "pos": [10.5, 64.0, 0.5], "id": 3}
        ex, state = world.session()
        clock = [1000.0]
        with patch.object(opening_window, "monotonic", side_effect=lambda: clock[0]):
            rules = RulePlanner()
            opening_window.record_night_wood_attempt(state)
            clock[0] += opening_window.RETRY_GAP_S + 1.0
            retry = rules._choose_night_starter(state, allow_wood=False, st=state.snapshot())
        self.assertIsNone(retry, "16 格内有怪时夜里不该再出去砍树")


if __name__ == "__main__":
    unittest.main()
