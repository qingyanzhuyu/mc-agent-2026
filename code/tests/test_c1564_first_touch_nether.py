"""C-1564: earn story/enter_the_nether before preparing a Nether expedition."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop import reset_world_memo
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import State
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_portal import first_touch_entry_ready, nether_preflight_missing
from mcagent.skills.portal_frame import Frame
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nether import NetherWorld, _active_world, _arrive, _move, _script_first_touch_return

_HS0_ITEMS = (
    {"slot": 1, "name": "obsidian", "count": 10},
    {"slot": 2, "name": "flint_and_steel", "count": 1},
    {"slot": 3, "name": "bread", "count": 3},
    {"slot": 4, "name": "cobblestone", "count": 13},
)
_ENTER_NETHER = "minecraft:story/enter_the_nether"


def _state(*, igniter=True, health=20.0, food=17):
    state = State()
    state.set_status({
        "ready": True, "alive": True, "dimension": "overworld", "pos": [0.5, 64.0, 0.5],
        "health": health, "food": food, "on_ground": True, "nearest_hostile": None,
    })
    state.set_inventory({"items": [dict(item) for item in _HS0_ITEMS
                                   if igniter or item["name"] != "flint_and_steel"]})
    return state


class FirstTouchReadinessTest(unittest.TestCase):
    def test_hs0_loadout_skips_the_expedition_checklist(self):
        state = _state()
        self.assertIn("nether_food>=4", nether_preflight_missing(state))
        self.assertIn("cobblestone>=16", nether_preflight_missing(state))

        skill, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertIsNone(skill, reason)
        self.assertFalse(args["build_only"])
        self.assertFalse(args["strict_preflight"])
        self.assertFalse(args["auto_bunker"])
        self.assertTrue(args["first_touch"])
        self.assertTrue(BuildAndEnterPortal(**args).can_start(state))

    def test_health_food_and_ignition_still_gate(self):
        for kwargs in ({"health": 9.9}, {"food": 5}, {"igniter": False}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(first_touch_entry_ready(_state(**kwargs)))
        self.assertTrue(first_touch_entry_ready(_state(health=10.0, food=6)))

    def test_a_lit_gate_needs_no_carried_igniter(self):
        state = _state(igniter=False)
        memo_for(state).record_active_portal((1, 64, 0), dimension="overworld")
        self.assertTrue(first_touch_entry_ready(state))

    def test_achievement_restores_the_expedition_checklist(self):
        state = _state()
        state.completed_advancements = {_ENTER_NETHER}

        skill, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertNotIn("first_touch", args)
        self.assertTrue(args["strict_preflight"])
        self.assertEqual(getattr(skill, "name", None), "gather_food", reason)

    def test_policy_keeps_return_pending_when_already_in_the_nether(self):
        state = _state()
        state.set_status({**state.st, "dimension": "minecraft:the_nether"})
        _, _, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertTrue(args["first_touch"])
        self.assertFalse(args["build_only"])

    def test_model_selected_portal_is_also_a_first_touch(self):
        skill = BuildAndEnterPortal(auto_bunker=True)
        RulePlanner().configure_dispatch(skill, _state())
        self.assertTrue(skill.args["first_touch"])
        self.assertFalse(skill.args["auto_bunker"])


class PreparedNetherDispatchTest(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        _COOLDOWN.clear()
        self.addCleanup(_COOLDOWN.clear)

    @staticmethod
    def _night_state(*, active=False, prepared=False, health=20.0, food=20):
        state = _state(health=health, food=food)
        state.set_status({**state.st, "is_day": False, "time_of_day": 15000})
        state.set_inventory({"items": [
            {**item, "count": {"bread": 8, "cobblestone": 40}.get(item["name"], item["count"])}
            if prepared else dict(item)
            for item in _HS0_ITEMS
            if not active or (item["name"] != "obsidian" and (prepared or item["name"] != "flint_and_steel"))
        ]})
        if active:
            memo_for(state).record_active_portal((1, 64, 0), dimension="overworld")
        else:
            frame = Frame((1, 64, 0), "x")
            memo_for(state).record_partial_portal(
                "overworld", frame.base, frame.axis, frame.ring[:3], stand=(0, 64, 0),
            )
        return state

    def test_prepared_first_crossing_stays_and_requests_bunker(self):
        state = self._night_state(active=True, prepared=True)
        self.assertEqual(nether_preflight_missing(state), [])
        planner = RulePlanner()
        supply, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNone(supply, reason)
        self.assertFalse(args["first_touch"])
        self.assertTrue(args["auto_bunker"])
        model = BuildAndEnterPortal(first_touch=True)
        planner.configure_dispatch(model, state)
        self.assertFalse(model.args["first_touch"])
        self.assertTrue(model.args["auto_bunker"])

        state.set_status({**state.st, "dimension": "minecraft:the_nether"})
        _, _, resumed = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertFalse(BuildAndEnterPortal(**resumed).args["first_touch"])

    def test_night_dispatch_crosses_only_an_active_portal(self):
        for active, prepared, health, food, should_cross in (
            (True, False, 20.0, 20, True),
            (True, True, 20.0, 20, True),
            (False, True, 20.0, 20, False),
            (True, True, 13.0, 20, False),
            (True, True, 20.0, 5, False),
        ):
            with self.subTest(active=active, prepared=prepared, health=health, food=food):
                reset_world_memo()
                state = self._night_state(active=active, prepared=prepared, health=health, food=food)
                planner = RulePlanner(ledger=(GOAL_MAP["enter_the_nether"],))
                choice = planner.choose(state)
                if should_cross:
                    self.assertIsInstance(choice.skill, BuildAndEnterPortal, choice.reason)
                    self.assertEqual(choice.skill.args["first_touch"], not prepared)
                    self.assertEqual(choice.skill.args["auto_bunker"], prepared)
                else:
                    self.assertNotIsInstance(choice.skill, BuildAndEnterPortal, choice.reason)


class FirstTouchReturnTest(unittest.TestCase):
    def _world(self, hazard=None):
        world = _active_world()
        arrive = _arrive()
        if hazard is None:
            world.queue("move_to", arrive)
        else:
            def arrive_outside_gate(w, *, pos, **kwargs):
                reply = arrive(w, pos=pos, **kwargs)
                w.st.update(hazard, pos=[80.5, 50.0, -29.5])
                return reply

            world.queue("move_to", arrive_outside_gate, _move)
        world.queue("advancements", {"advancements": [{"id": _ENTER_NETHER, "status": "completed"}]})
        _script_first_touch_return(world)
        return world

    def test_crossing_waits_in_the_gate_and_returns_without_a_bunker(self):
        world = self._world()
        world.items["cobblestone"] = 32
        ex, state = world.session()
        with patch("mcagent.skills.nether.build_nether_bunker_flow", return_value=iter(())) as bunker:
            steps = drive(BuildAndEnterPortal(first_touch=True, auto_bunker=True), ex, state)

        landing = next(step for step in steps if step["op"] == "portal_landing")
        self.assertTrue(landing["advancement_confirmed"])
        self.assertIn("wait_portal", [step["op"] for step in steps])
        self.assertEqual(steps[-1]["op"], "portal_return")
        bunker.assert_not_called()
        self.assertEqual(world.st["dimension"], "overworld")
        memo = memo_for(state)
        self.assertTrue(memo.has_active_portal(dimension="overworld"))
        self.assertTrue(memo.has_active_portal(dimension="the_nether"))
        survey, = memo.nether_landings()
        self.assertTrue(survey["complete"])
        self.assertEqual(survey["source_portal"], landing["source_portal"])
        self.assertEqual(survey["portal"], [80, 50, -31])
        world.assert_exhausted()

    def test_hazards_step_straight_back_into_the_frame(self):
        for hazard in ({"in_lava": True}, {"nearest_hostile": {"name": "zombified_piglin", "dist": 2.5}},
                       {"health": 17.0}):
            with self.subTest(hazard=hazard):
                world = self._world(hazard)
                ex, state = world.session()
                steps = drive(BuildAndEnterPortal(first_touch=True), ex, state)

                landing = next(i for i, step in enumerate(steps) if step["op"] == "portal_landing")
                retreat = steps[landing + 1]
                self.assertEqual(retreat["purpose"], "return_portal")
                self.assertEqual(retreat["pos"], [80, 50, -31])
                self.assertEqual(world.st["dimension"], "overworld")
                world.assert_exhausted()

    def test_damage_during_survey_returns_before_waiting(self):
        world = self._world({})

        def hurt_during_read(w, **kwargs):
            w.st["health"] -= 3
            return {"entities": []}

        world.queue("get_entities", hurt_during_read)
        ex, state = world.session()
        steps = drive(BuildAndEnterPortal(first_touch=True), ex, state)

        survey, = memo_for(state).nether_landings()
        self.assertEqual(survey["interrupted"], "hurt")
        landing = next(i for i, step in enumerate(steps) if step["op"] == "portal_landing")
        self.assertEqual(steps[landing + 1]["purpose"], "return_portal")
        self.assertEqual(steps[-1]["op"], "portal_return")
        world.assert_exhausted()

    def test_resuming_in_the_nether_also_returns(self):
        world = NetherWorld()
        _arrive()(world, pos=None)
        _script_first_touch_return(world, after_stop=False)
        ex, state = world.session()
        steps = drive(BuildAndEnterPortal(first_touch=True), ex, state)

        self.assertEqual(steps[-1]["op"], "portal_return")
        self.assertEqual(world.st["dimension"], "overworld")
        world.assert_exhausted()
