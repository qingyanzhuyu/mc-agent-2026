"""C-1553: a carried obsidian frame pins the objective; no flat ground still builds."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.breakout_control import BreakoutConfig, BreakoutControl, chunk_of
from mcagent.loop.goals import GOAL_MAP
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import base as skill_base
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_c1527_gallery_portal import _CampWorld
from test_nether import _equip

DIAMOND = "minecraft:story/mine_diamond"


class GroundFoundationTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)

    def test_no_flat_site_levels_a_four_wide_foundation(self):
        # One standing block only: the 32 m worksite search (patched empty) cannot
        # prepare a 4x1 apron, so the cobblestone foundation fallback must build it.
        world = _CampWorld(self, items={"obsidian": 10, "cobblestone": 6, "flint_and_steel": 1,
                                        "diamond_pickaxe": 1})
        world.blocks = {(0, 63, 0): "stone"}
        world.st.update(pos=[0.5, 64.0, 0.5], is_day=True, time_of_day=1000)
        ex, state = world.session()
        world.queue("equip", _equip, _equip, _equip)
        world.queue("interact", _CampWorld.ignite)

        with patch("mcagent.skills.nether_portal.worksite_candidates", return_value=iter(())):
            drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=400)

        frame = world.frame
        self.assertIsNotNone(frame, "the 4x1 cobblestone foundation fallback never built a frame")
        self.assertEqual(set((x, y, z) for x, y, z in world.blocks
                             if world.blocks[(x, y, z)] == "obsidian"), set(frame.ring))
        base = {frame.at(u, 0) for u in range(4)}
        self.assertEqual({(x, y - 1, z) for x, y, z in base},
                         {cell for cell, name in world.blocks.items() if name == "cobblestone"})
        self.assertEqual(len(base), 4)


class _StickyFixture:
    def __init__(self, case, *, igniter=True, cobblestone=40):
        self.case = case
        self.now = 100.0
        self.state = State()
        self.state.set_status(dict(ready=True, alive=True, dimension="overworld", pos=[0.5, 64, 0.5],
                                   health=20, food=20, armor_points=9, on_ground=True, is_day=True))
        items = dict(diamond_pickaxe=1, diamond=8, glass_bottle=1, campfire=1, water_bucket=1,
                     shield=1, cooked_beef=12, crafting_table=1, oak_log=8, stick=16, obsidian=10,
                     cobblestone=cobblestone)
        if igniter:
            items["flint_and_steel"] = 1
        self.state.set_inventory({
            "items": [{"name": k, "count": v} for k, v in items.items() if v],
            "armor": {"feet": {"name": "diamond_boots", "count": 1}},
        })
        memo_for(self.state).record_landmark("bee_nest", (8, 64, 0))

    def planner(self):
        ledger = tuple(GOAL_MAP[g] for g in
                       ("enter_the_nether", "wax_on", "minecraft_trials_edition", "axolotl_in_a_bucket"))
        planner = CampaignPlanner(
            ledger=ledger, max_seconds=0, clock=lambda: self.now,
            include_stages=("draft", "candidate", "graduated", "live"),
        )
        planner.rules.completed_advancements.update({
            DIAMOND, "minecraft:story/iron_tools", "minecraft:story/smelt_iron",
            "minecraft:story/shiny_gear",
        })
        return planner


class NetherStickyTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)

    def test_frame_and_igniter_pin_the_objective_over_side_trips(self):
        fixture = _StickyFixture(self)
        planner = fixture.planner()

        decision = planner.select(fixture.state, [])

        self.assertIsNotNone(decision.objective)
        self.assertEqual(decision.objective.goal_id, "enter_the_nether")
        self.assertEqual(decision.skill.name, "build_and_enter_portal")

    def test_model_menu_keeps_the_carried_frame_gate(self):
        fixture = _StickyFixture(self)
        inv = fixture.state.inventory
        fixture.state.set_inventory({**inv, "items": [
            *inv["items"], {"name": "honeycomb", "count": 1}, {"name": "copper_block", "count": 1},
        ]})
        planner = fixture.planner()

        with patch.object(planner._strategy, "_nether_portal_sticky", return_value=False):
            ungated = planner.build_context(fixture.state)
        self.assertIn("wax_on", [c.goal_id for c in ungated.eligible_goals])

        menu = planner.build_context(fixture.state)
        self.assertEqual([c.goal_id for c in menu.eligible_goals], ["enter_the_nether"])

    @staticmethod
    def _block_portal(planner, fixture):
        first = planner.select(fixture.state, [])
        assert first.objective is not None and first.objective.goal_id == "enter_the_nether"
        planner.record_environment_block(first.skill, EnvBlocked(
            "地下门厅四向邻墙均不合格：按返表流程回地面",
            missing_predicate="safe_portal_site",
            searched_volume="地下当前矿道四向邻墙的 4x5x2 门厅及外圈",
            wake_on="cooldown", retry_after_s=5.0,
        ), fixture.state)
        return first

    def test_env_block_waits_for_the_portal_instead_of_switching(self):
        fixture = _StickyFixture(self)
        planner = fixture.planner()
        self._block_portal(planner, fixture)

        blocked = planner.select(fixture.state, [])

        self.assertIsNone(blocked.skill, "a side trip was dispatched during the portal env block")
        self.assertTrue(blocked.objective is None or blocked.objective.goal_id == "enter_the_nether")

        fixture.now += 6.0
        retried = planner.select(fixture.state, [])
        self.assertIsNotNone(retried.objective)
        self.assertEqual(retried.objective.goal_id, "enter_the_nether")
        self.assertEqual(retried.skill.name, "build_and_enter_portal")

    def test_circuit_breaker_hold_does_not_treat_the_portal_as_an_environment_block(self):
        fixture = _StickyFixture(self)
        planner = fixture.planner()
        control = planner.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)
        for elapsed in range(-4, 0):
            now = fixture.now + elapsed
            control.observe(now, chunk_of(fixture.state), tuple(fixture.state.pos), {}, 0)
            control.failure(now, "enter_the_nether", "build_and_enter_portal", ("replan", "stalled"))
        control.dispatched(2)

        decision = planner.select(fixture.state, [])

        self.assertNotIn("等待下界门环境复核", decision.reason)
        self.assertNotEqual(getattr(decision.objective, "goal_id", None), "enter_the_nether")

    def test_without_the_sticky_gate_the_block_would_switch_away(self):
        # Control for the regression above: disable only the C-1553 gate.
        fixture = _StickyFixture(self)
        planner = fixture.planner()
        with patch("mcagent.loop.strategy.StrategyOrchestrator._nether_portal_sticky",
                   return_value=False):
            self._block_portal(planner, fixture)
            switched = planner.select(fixture.state, [])

        self.assertTrue(switched.objective is None or switched.objective.goal_id != "enter_the_nether")

    def test_interrupted_build_is_dispatched_again(self):
        fixture = _StickyFixture(self)
        planner = fixture.planner()
        first = planner.select(fixture.state, [])
        self.assertEqual(first.skill.name, "build_and_enter_portal")

        second = planner.select(fixture.state, ["build_and_enter_portal: 站位不稳：铸门时未保持原干燥承重站位"])

        self.assertIsNotNone(second.objective)
        self.assertEqual(second.objective.goal_id, "enter_the_nether")
        self.assertEqual(second.skill.name, "build_and_enter_portal")


if __name__ == "__main__":
    unittest.main()
