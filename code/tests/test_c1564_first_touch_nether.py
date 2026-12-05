"""C-1564: the first Nether touch only earns story/enter_the_nether, then goes back.

The hs0 bot was held by the expedition checklist (four cooked portions, 16 sealing
blocks) while it already carried ten obsidian and flint_and_steel.  The first crossing
must skip that list, cross once, and return through the same gate immediately.
"""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import State
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_portal import (
    first_touch_entry_ready, nether_entry_achieved, nether_preflight_missing,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_nether import NetherWorld, _active_world, _arrive, _move

_HS0_ITEMS = (
    {"slot": 1, "name": "obsidian", "count": 10},
    {"slot": 2, "name": "flint_and_steel", "count": 1},
    {"slot": 3, "name": "bread", "count": 3},
    {"slot": 4, "name": "cobblestone", "count": 13},
)
_ENTER_NETHER = "minecraft:story/enter_the_nether"


def _state(*, items=_HS0_ITEMS, health=20.0, food=17, achievement=False) -> State:
    state = State()
    state.set_status({
        "ready": True, "alive": True, "dimension": "overworld", "pos": [28160.5, 64.0, 10240.5],
        "health": health, "food": food, "on_ground": True, "nearest_hostile": None,
    })
    state.set_inventory({"items": [dict(item) for item in items]})
    if achievement:
        state.completed_advancements = {_ENTER_NETHER}
    return state


def _arrive_then(world, change):
    """Entry reply that then mutates the nether landing evidence."""

    def respond(w, *, pos, **kwargs):
        reply = _arrive()(w, pos=pos)
        change(w)
        return reply

    return respond


def _scripted_status(world, *, after_stop=True):
    """Flip to the overworld only while the first-touch return flow is waiting.

    The nether landing already covers the feet cell, so the return flow never moves;
    without gating on the /stop receipt the very first nether status read (still inside
    traverse_portal) would fall back to the overworld too early.
    """
    arm = {"ready": not after_stop, "reads": 0}
    if after_stop:
        original_stop = world.stop

        def stop(*args, **kwargs):
            arm["ready"] = True
            return original_stop(*args, **kwargs)

        world.stop = stop
    flip_after = 2 if after_stop else 4

    def status(timeout=10):
        snap = GridWorld.status(world)
        try:
            cell = tuple(math.floor(v) for v in snap.get("pos") or ())
        except (TypeError, ValueError):
            cell = ()
        if arm["ready"] and "nether" in str(snap.get("dimension")):
            arm["reads"] += 1
            if arm["reads"] >= flip_after and cell == (80, 50, -31):
                world.st.update(dimension="overworld", pos=[0.5, 64.0, 0.5],
                                in_lava=False, on_fire=False, nearest_hostile=None)
                return GridWorld.status(world)
        return snap

    return status


class FirstTouchReadinessTest(unittest.TestCase):
    def test_hs0_loadout_is_ready_despite_missing_expedition_supplies(self):
        state = _state()
        self.assertIn("nether_food>=4", nether_preflight_missing(state))
        self.assertIn("cobblestone>=16", nether_preflight_missing(state))
        self.assertFalse(nether_entry_achieved(state))
        self.assertTrue(first_touch_entry_ready(state))

    def test_health_food_and_ignition_floors_still_gate(self):
        cases = (
            {"health": 9.9},
            {"food": 5},
            {"items": tuple(item for item in _HS0_ITEMS if item["name"] != "flint_and_steel")},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                self.assertFalse(first_touch_entry_ready(_state(**kwargs)))

    def test_a_lit_gate_needs_no_carried_igniter(self):
        state = _state(items=tuple(item for item in _HS0_ITEMS if item["name"] != "flint_and_steel"))
        memo_for(state).record_active_portal((28160, 64, 10240), dimension="overworld")
        self.assertTrue(first_touch_entry_ready(state))

    def test_achievement_restores_the_expedition_checklist(self):
        state = _state(achievement=True)
        self.assertTrue(nether_entry_achieved(state))
        self.assertFalse(first_touch_entry_ready(state))

    def test_policy_dispatches_the_first_touch_without_the_checklist(self):
        planner = RulePlanner()

        skill, reason, args = planner._apply_nether_preflight(_state(), "build_and_enter_portal", {})

        self.assertIsNone(skill, reason)
        self.assertFalse(args["build_only"])
        self.assertFalse(args["strict_preflight"])
        self.assertFalse(args["auto_bunker"])
        self.assertTrue(args["first_touch"])
        self.assertTrue(BuildAndEnterPortal(**args).can_start(_state()))

    def test_policy_skips_preflight_even_for_a_bare_autonomous_planner(self):
        # The hs0 failure was an autonomous run: "还没拿成就" applies regardless of focus.
        planner = RulePlanner()
        self.assertFalse(planner._autonomous_target)
        _, _, args = planner._apply_nether_preflight(_state(), "build_and_enter_portal", {})
        self.assertTrue(args["first_touch"])

    def test_policy_restores_the_checklist_after_the_achievement(self):
        skill, reason, args = RulePlanner()._apply_nether_preflight(
            _state(achievement=True), "build_and_enter_portal", {},
        )
        self.assertNotIn("first_touch", args)
        self.assertTrue(args["strict_preflight"])
        self.assertEqual(getattr(skill, "name", None), "gather_food", reason)

    def test_policy_keeps_return_pending_when_already_in_the_nether(self):
        state = _state()
        state.st.update(dimension="minecraft:the_nether")
        _, _, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertTrue(args["first_touch"])
        self.assertFalse(args["build_only"])

    def test_model_selected_skill_also_gets_the_first_touch_flag(self):
        planner = RulePlanner()
        skill = BuildAndEnterPortal()
        planner.configure_dispatch(skill, _state())
        self.assertTrue(skill.args["first_touch"])
        self.assertFalse(skill.args["auto_bunker"])


class FirstTouchReturnTest(unittest.TestCase):
    def _world(self, *, change=None, extra_move=None):
        world = _active_world()
        world.queue("move_to", _arrive_then(world, change) if change else _arrive(), *([_move] if extra_move else []))
        world.queue("advancements", {"advancements": [
            {"id": _ENTER_NETHER, "status": "completed"},
        ]})
        world.status = _scripted_status(world)
        return world

    def test_crossing_returns_through_the_gate_without_a_bunker(self):
        # The portal landing already covers the bot's feet cell, so it waits in place.
        world = self._world()
        ex, state = world.session()
        with patch("mcagent.skills.nether.build_nether_bunker_flow", return_value=iter(())) as bunker:
            steps = drive(BuildAndEnterPortal(first_touch=True), ex, state)

        ops = [step["op"] for step in steps if step]
        self.assertIn("portal_landing", ops)
        self.assertIn("portal_return", ops)
        self.assertEqual([step for step in steps if step and step["op"] == "place"], [])
        bunker.assert_not_called()
        self.assertEqual(world.st["dimension"], "overworld")
        memo = memo_for(state)
        self.assertTrue(memo.has_active_portal(dimension="overworld"))
        self.assertTrue(memo.has_active_portal(dimension="the_nether"))
        world.assert_exhausted()

    def _stepped_back(self, change):
        world = self._world(change=lambda w: (change(w), w.st.update(pos=[80.5, 50.0, -29.5])),
                            extra_move=True)
        ex, state = world.session()
        steps = drive(BuildAndEnterPortal(first_touch=True), ex, state)

        returns = [step for step in steps if step and step.get("purpose") == "return_portal"]
        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0]["pos"], [80, 50, -31])
        self.assertEqual(world.st["dimension"], "overworld")
        world.assert_exhausted()

    def test_lava_on_the_landing_steps_back_into_the_frame(self):
        self._stepped_back(lambda w: w.st.update(in_lava=True))

    def test_hostile_within_three_blocks_steps_back_into_the_frame(self):
        self._stepped_back(lambda w: w.st.update(
            nearest_hostile={"name": "zombified_piglin", "dist": 2.5}))

    def test_losing_health_on_the_landing_steps_back_into_the_frame(self):
        self._stepped_back(lambda w: w.st.update(health=17.0))

    def test_resuming_in_the_nether_also_returns(self):
        world = NetherWorld()
        _arrive()(world, pos=None)
        world.status = _scripted_status(world, after_stop=False)
        ex, state = world.session()
        steps = drive(BuildAndEnterPortal(first_touch=True), ex, state)

        self.assertIn("portal_return", {step["op"] for step in steps if step})
        self.assertEqual(world.st["dimension"], "overworld")
        world.assert_exhausted()


if __name__ == "__main__":
    unittest.main()
