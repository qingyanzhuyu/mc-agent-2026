import time
import unittest
from unittest.mock import patch

from mcagent.loop.policy import GOAL_MAP, _extract_escape_intent
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.nether import MineObsidian
from mcagent.skills.nether_portal import Frame
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_cast_shallow_water import status
from test_escape_water import EscapeWorld
import test_portal_enchant_obsidian as portal_tests


class PortalAndWaterTests(unittest.TestCase):
    def test_counts_placed_obsidian_toward_day_and_night_stock(self):
        goal = GOAL_MAP["enter_the_nether"]
        for stock, expected in ((10, "mine_obsidian"), (11, "build_and_enter_portal")):
            with self.subTest(stock=stock):
                planner, state = portal_tests.PortalEnchantObsidianTests.setup_trip(
                    self, "pending", obsidian=stock, water_bucket=1,
                )
                frame = Frame((0, 64, -3), "x")
                memo_for(state).record_partial_portal(
                    "overworld", frame.base, frame.axis, frame.ring[:3], stand=(0, 64, -2),
                )
                skill, reason, _ = planner._diagnose_goal_skill(goal, goal.args_dict, state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual(skill.name, expected)
                with (patch.object(planner, "_post_diamond_quota", return_value=1),
                      patch("mcagent.loop.policy._night_mine_goal_pending", return_value=True)):
                    need = planner._night_portal_obsidian_need(state)
                if stock == 10:
                    self.assertEqual(skill.args["count"], 11)
                    self.assertEqual(need, 11)
                else:
                    self.assertIsNone(need)

    def test_waits_for_fourteen_obsidian_while_either_lead_remains(self):
        goal = GOAL_MAP["enter_the_nether"]
        for lead in ("obsidian", "lava_source"):
            with self.subTest(lead=lead):
                planner, state = portal_tests.PortalEnchantObsidianTests.setup_trip(
                    self, "pending", obsidian=10, water_bucket=1,
                )
                memo = memo_for(state)
                if lead == "lava_source":
                    memo.mark_depleted((2, 63, 0), category="obsidian")
                    memo.record_seen("lava_source", "lava", (3, 63, 0))
                key = MineObsidian(count=14).cooldown_key(state)
                with patch.dict(_COOLDOWN, {key: 1002}), patch.object(time, "time", return_value=1000) as clock:
                    skill, reason, remaining = planner._diagnose_goal_skill(goal, goal.args_dict, state)
                    self.assertIsNone(skill, reason)
                    self.assertEqual(remaining, 2)
                    clock.return_value = 1002
                    skill, reason, _ = planner._diagnose_goal_skill(goal, goal.args_dict, state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual((skill.name, skill.args["count"]), ("mine_obsidian", 14))

    def test_falls_back_to_ten_block_portal_when_both_leads_are_consumed(self):
        planner, state = portal_tests.PortalEnchantObsidianTests.setup_trip(self, "pending", obsidian=10)
        goal = GOAL_MAP["enter_the_nether"]
        memo = memo_for(state)
        memo.mark_depleted((2, 63, 0), category="obsidian")
        memo.record_seen("lava_source", "lava", (3, 63, 0))
        memo.observe_lava((3, 63, 0), "obsidian", fresh=True)
        planner.record_environment_block(MineObsidian(count=14), EnvBlocked(
            "该矿面不可达", missing_predicate="obsidian_source", searched_volume="当前矿面",
            wake_on="cooldown", retry_after_s=60,
        ), state)
        skill, reason, _ = planner._diagnose_goal_skill(goal, goal.args_dict, state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "build_and_enter_portal")

    def test_bobbing_at_night_does_not_request_emergency_surface(self):
        state = State()
        state.set_status(status(pos=[0.5, 35.2, 0.5], on_ground=False))
        self.assertIsNone(_extract_escape_intent(state))

    def test_failed_swim_places_adjacent_tread_and_checks_dry_landing(self):
        def failed_swim(*args, **kwargs):
            yield {"op": "move_to", "error_code": "path_not_found"}
            return False

        for dry in (True, False):
            with self.subTest(dry=dry):
                world = EscapeWorld(pos=(0.5, 35.2, 0.5), blocks={
                    (0, 34, 0): "stone", (0, 35, 0): "water",
                    (1, 34, 0): "stone", (1, 35, 0): "water",
                }, items={"cobblestone": 1}, in_water=True)
                world.st["on_ground"] = False

                def land(req):
                    if req.get("forward"):
                        self.assertEqual(world.blocks[1, 35, 0], "cobblestone")
                        if dry:
                            world.st.update(pos=[1.5, 36, 0.5], in_water=False, on_ground=True)

                world.on_control = land
                ex, state = world.session()
                skill = EmergencyEscape(intent="surface")
                with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=failed_swim):
                    if dry:
                        drive(skill, ex, state)
                        self.assertEqual(skill.verify_done(state), "")
                    else:
                        with self.assertRaises(Replan):
                            drive(skill, ex, state)
                self.assertEqual(world.blocks[1, 35, 0], "cobblestone")
                self.assertEqual(state.st["in_water"], not dry)

    def test_without_blocks_clears_a_safe_low_roof_on_first_failure(self):
        roof = (0, 37, 0)
        world = EscapeWorld(pos=(0.5, 35.2, 0.5), blocks={
            (0, 34, 0): "stone", (0, 35, 0): "water", roof: "stone",
            (1, 35, 0): "stone", (2, 35, 0): "stone",
        }, items={"stone_pickaxe": 1}, in_water=True)
        world.st["on_ground"] = False

        def land(req):
            if req.get("forward"):
                self.assertNotIn(roof, world.blocks)
                world.st.update(pos=[1.5, 36, 0.5], in_water=False, on_ground=True)

        world.on_control = land
        ex, state = world.session()
        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                   return_value=lambda *args, **kwargs: iter(())):
            steps = drive(EmergencyEscape(intent="surface"), ex, state)
        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "dig"], [roof])
        self.assertFalse(state.st["in_water"])
