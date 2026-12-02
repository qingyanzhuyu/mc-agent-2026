"""Offline regressions for main-loop startup."""
import tempfile
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop, SoakObserver
from mcagent.loop.policy import PlanDecision
from mcagent.runtime import State
from mcagent.skills.testing import CountingExecutor
from tests.test_loop_soak import RichGridWorld


class TestCampaignStartupAdvancements(unittest.TestCase):
    def test_first_selection_uses_server_progress_even_after_inventory_loss(self):
        for with_observer in (True, False):
            with self.subTest(with_observer=with_observer), tempfile.TemporaryDirectory() as tmp:
                observer = SoakObserver(tmp) if with_observer else None
                self._run_first_selection(observer=observer)

    def test_first_selection_still_runs_when_startup_progress_request_fails(self):
        self._run_first_selection(error=ApiError("network", "advancements unavailable"))

    def _run_first_selection(self, *, observer=None, error=None):
        advancement = "minecraft:story/iron_tools"
        world = RichGridWorld(items={})
        world.completed_advancements = [advancement]
        state = State()
        planner = CampaignPlanner(mode="campaign", min_verified="offline")
        cfg = LoopConfig(target_goal=None, enable_monitor=False, enable_roadside_scan=False, idle_sleep_s=0)
        loop = MainLoop(world, state, CountingExecutor(world, state), planner,
                        config=cfg, observer=observer, log=lambda *_: None)
        expected = {advancement} if error is None else set()

        def select(_state, _recent_failures):
            self.assertEqual(planner.rules.completed_advancements, expected)
            if observer is not None:
                self.assertEqual(set(observer.server_advancements), expected)
            fetch.assert_called_once_with(status="completed", include_recipes=False)
            return PlanDecision(None, "idle", "end after first selection")

        with patch.object(world, "advancements", wraps=world.advancements, side_effect=error) as fetch:
            with patch.object(planner, "select", side_effect=select) as first_select:
                loop.run()
        first_select.assert_called_once()
