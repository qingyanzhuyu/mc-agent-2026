from __future__ import annotations

import json
import unittest
from threading import Event
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.shelter_yield import DayShelterYield
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.loop.surface_stock import SurfaceWoodRefill
from mcagent.planner.llm import LLMClient
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.combat_eval import should_relog_clear_hostiles
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.surface_return import ReturnToSurface, remember_underground
from mcagent.skills.world_memo import memo_for
from mcagent.skills.testing import GridWorld, drive
from tests.test_night_respawn_bury import CAP, D1, D2, RespawnWorld, edits, shaft
from tests.test_relog_mob_clear_v2 import RelogWorld, mob
from tests.test_underground_surface_return_gate import CutPillarWorld


class DispatchGapTests(unittest.TestCase):
    def setUp(self):
        self.world = GridWorld(pos=(80.5, 64, 80.5), items={"oak_log": 1})
        self.world.st.update(is_day=True, time_of_day=6000, on_ground=True)
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(ledger=())

    def test_recent_objective_miss_dispatches_without_an_idle_tick(self):
        with patch.object(self.planner._strategy, "select", return_value=PlanDecision(
            None, "idle", "no executable objective", objective_trigger="no_tactical_skill",
        )):
            decision = self.planner.select(self.state, [])
        self.assertEqual(decision.skill.name, "gather_wood")
        self.assertTrue(decision.filler)

    def test_pending_model_dispatches_short_rule_work(self):
        planner = CampaignPlanner(strategy="llm", ledger=(), require_iron=False)
        started, release = Event(), Event()
        self.addCleanup(release.set)

        def model(_prompt):
            started.set()
            release.wait(2)

        self.assertTrue(planner.scheduler.notify("objective", "observed", ask_override=model))
        self.assertTrue(started.wait(1))
        with patch.object(planner._strategy, "select", return_value=PlanDecision(None, "idle", "waiting for model")):
            decision = planner.select(self.state, [])
        self.assertEqual(decision.skill.name, "gather_wood")
        self.assertTrue(decision.filler)
        self.assertTrue(planner.scheduler.has_pending())

    def test_running_loop_uses_rule_work_while_compatibility_menu_waits(self):
        started, release = Event(), Event()
        self.addCleanup(release.set)

        def post(*_args):
            started.set()
            release.wait(2)
            return 200, json.dumps({"choices": [{"message": {"content": json.dumps({
                "skill": "gather_wood", "args": {"count": 16}, "why": "supplement stock",
            })}, "finish_reason": "stop"}]})

        llm = LLMClient(key="offline", poster=post)
        planner = CampaignPlanner(strategy="rule", use_llm=True, llm=llm)
        MainLoop(self.world, self.state, self.ex, planner, log=lambda _: None)
        first = planner.select(self.state, [])
        self.assertTrue(started.wait(1))
        self.assertIsNotNone(first.skill)
        self.assertNotEqual(first.source, "llm")
        self.assertTrue(planner.scheduler.has_pending())
        release.set()
        planner.scheduler._worker.join(2)
        self.assertEqual(planner.select(self.state, []).source, "llm")

    def test_relocation_without_candidates_has_local_shelter_fallback(self):
        world = RespawnWorld(blocks=shaft(support=True))
        ex, state = world.session()
        with (patch("mcagent.loop.policy.try_relocation_skill", return_value=None),
              patch("mcagent.loop.starter_skills.PROTECTED_ZONES", [])):
            choice = self.planner.make_relocate_skill(state)
            self.assertEqual(choice.name, "night_shelter")
            drive(choice, ex, state)
        self.assertEqual(edits(world), [("dig", D1), ("dig", D2), ("place", CAP)])
        self.assertTrue(state.is_in_sealed_shelter())

    def test_verified_ascent_wakes_wood_refill_once_without_underground_planning(self):
        world = CutPillarWorld()
        world.st.update(is_day=True, time_of_day=6000)
        ex, state = world.session()
        refill = SurfaceWoodRefill()
        remember_underground(state)
        drive(ReturnToSurface(), ex, state)
        state.refresh_inventory(ex.client)
        self.assertEqual(refill.take(self.planner.rules, state).args["count"], 16)
        self.assertIsNone(refill.take(self.planner.rules, state))

    def test_coal_radar_records_observed_outcrop_once_pick_is_ready(self):
        coal = (160, 64, 90)
        with patch.object(self.world, "find_blocks", create=True, side_effect=lambda types, **kw: {
            "blocks": [{"name": "coal_ore", "pos": coal}] if "coal_ore" in types and kw["radius"] >= 80 else [],
        }):
            loop = MainLoop(self.world, self.state, self.ex, self.planner, log=lambda _: None,
                            config=LoopConfig(enable_monitor=False, enable_roadside_scan=True))
            self.state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1}]})
            loop._maybe_radar_scan()
            loop._radar_pending.result(timeout=2)
            loop._maybe_radar_scan()
        self.assertEqual([ore.pos for ore in memo_for(self.state).query("coal_ore")], [coal])

    def test_escape_failure_does_not_relog_against_one_zombie_with_iron_kit(self):
        world = RelogWorld()
        world.items["iron_sword"] = 1
        world.st["armor_points"] = 6
        world.set_mobs([mob("zombie", 1, 3)])
        ex, state = world.session()
        self.assertIsNone(should_relog_clear_hostiles(ex, state, None, escape_failed=True))
        world.set_mobs([mob("creeper", 2, 3)])
        state.set_status(world.status())
        self.assertIsNotNone(should_relog_clear_hostiles(ex, state, None, escape_failed=True))

    def test_daytime_shelter_failures_hold_only_the_original_chunk(self):
        now = 100.0
        rules = DayShelterYield(lambda: now)
        for _ in range(2):
            rules.begin(BuildSpawnShelter(), self.state)
            rules.finish_attempt("build_spawn_shelter", False, 2, (), ())
            now += 1
        self.assertTrue(rules.suspended(self.state))
        self.world.st["pos"][0] += 16
        self.state.set_status(self.world.status())
        self.assertFalse(rules.suspended(self.state))
        self.world.st["pos"][0] -= 16
        self.state.set_status(self.world.status())
        now += 300
        self.assertFalse(rules.suspended(self.state))

    def test_bound_respawn_bed_stops_new_daytime_shelter(self):
        memo_for(self.state).set_respawn_bed((80, 64, 81), (80, 64, 82), "white_bed")
        self.assertTrue(DayShelterYield(lambda: 100).suspended(self.state))
