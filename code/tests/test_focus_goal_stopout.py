"""Offline CLI-to-loop regression for the end of a focused segment."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from mcagent.client import Config
from mcagent.loop import CampaignPlanner, MainLoop, reset_world_memo
from mcagent.loop import __main__ as cli
from mcagent.skills import base as skill_base
from mcagent.skills.testing import CountingExecutor
from tests.test_cooldown_state_machine import _FakeClock, _patch_clock
from tests.test_loop_multi_goal import _island_blocks
from tests.test_loop_soak import RichGridWorld
from tests.test_loop_stop_loss_and_caps import _make_dummy_llm


class FocusGoalStopoutTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        skill_base._COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(skill_base._COOLDOWN.clear)

    def _run_segment(self, world, goal, *flags, exhausted=False):
        """Use the real CLI wiring, planner and engine; replace only the gateway and clock."""
        world.st.update(is_day=True, dimension="overworld")
        world.terrain_view = Mock()
        world.terrain_view.stats.return_value = dict(sections=0, saved_block_reads=0, fallback_block_reads=0)
        clock = _FakeClock()
        logs = []
        selected = []

        def new_loop(client, state, executor, planner, *, config, observer):
            config.enable_monitor = config.enable_mob_relog = config.enable_roadside_scan = False
            if exhausted:
                planner.rules.ep_goal_fails[goal] = planner.rules.ledger_map[goal].max_fails_per_ep
            select = planner.select

            def select_and_tick(state, recent_failures):
                decision = select(state, recent_failures)
                selected.append((planner.target_goal, decision.skill.name if decision.skill else None))
                clock.advance(1)
                return decision

            planner.select = select_and_tick
            return MainLoop(client, state, executor, planner, config=config, observer=observer, log=logs.append,
                            clock=clock, sleep=clock.sleep)

        with (
            _patch_clock(clock), redirect_stdout(io.StringIO()) as stdout,
            patch.object(Config, "load", return_value=Config("http://127.0.0.1:8787/api/v1", "", "")),
            patch.object(cli, "Client", return_value=world),
            patch.object(cli, "Executor", side_effect=lambda client, state, **_: CountingExecutor(client, state)),
            patch.object(cli, "MainLoop", side_effect=new_loop) as build_loop,
        ):
            rc = cli.main(["--local-target", "--user", "offline-test", "--goal", goal, "--max-seconds", "3", *flags])
        self.assertEqual(rc, 0)
        return stdout.getvalue(), logs, selected, build_loop.call_args.args[3]

    def test_stopout_returns_to_campaign_and_runs_until_time_budget(self):
        world = RichGridWorld(blocks=_island_blocks(), items={"oak_log": 7})
        output, logs, selected, planner = self._run_segment(world, "wax_on", "--no-stop-on-goal", exhausted=True)

        self.assertIn("max_seconds_reached", output)
        self.assertEqual(selected[0], ("wax_on", None))
        self.assertEqual(selected[1], (None, "craft_gear"))
        self.assertTrue(world.items.get("wooden_pickaxe"))
        self.assertIsNone(planner.rules.target_goal)
        self.assertEqual(sum("定向目标止损，转自由玩" in line for line in logs), 1)

        # Now wax_on has enough material, but it must not come back as a new objective.
        world.items.update(honeycomb=1, copper_block=1, iron_pickaxe=1)
        _, state = world.session()
        planner.rules.ep_goal_fails.pop("wax_on")
        self.assertIn("wax_on", {step.root_goal.id for step in CampaignPlanner().rules._rank(state)})
        self.assertNotIn("wax_on", {step.root_goal.id for step in planner.rules._rank(state)})

    def test_without_flag_exhaustion_still_ends_the_episode(self):
        world = RichGridWorld(blocks=_island_blocks(), items={"oak_log": 7})
        output, logs, selected, _ = self._run_segment(world, "wax_on", exhausted=True)

        self.assertIn("goal_stopped_out", output)
        self.assertEqual(selected, [("wax_on", None)])
        self.assertFalse(any("转自由玩" in line for line in logs))

    def test_earning_the_target_also_returns_to_campaign(self):
        world = RichGridWorld(blocks=_island_blocks())
        output, logs, selected, _ = self._run_segment(world, "prep_wood", "--no-stop-on-goal")

        self.assertIn("max_seconds_reached", output)
        self.assertEqual(selected[0], ("prep_wood", "gather_wood"))
        self.assertEqual(selected[1], (None, "craft_gear"))
        self.assertTrue(world.items.get("wooden_pickaxe"))
        self.assertEqual(sum("定向目标达成，转自由玩" in line for line in logs), 1)

    def test_skill_only_llm_cannot_restart_the_stopped_goal(self):
        world = RichGridWorld(blocks=_island_blocks(), items={"oak_log": 7, "iron_pickaxe": 1, "honeycomb": 1})
        world.st.update(is_day=True, dimension="overworld")
        _, state = world.session()
        planner = CampaignPlanner(
            target_goal="wax_on", use_llm=True,
            llm=_make_dummy_llm("harvest_honey_wax", {"mode": "wax_on"}),
        )
        self.assertEqual(planner.select(state, []).source, "llm")

        planner.release_target_goal(state, stopped_out=True)
        decision = planner.select(state, [])
        self.assertTrue(any("本轮已止损" in error for error in decision.llm_errors))
        self.assertNotEqual(decision.skill.name if decision.skill else None, "harvest_honey_wax")
