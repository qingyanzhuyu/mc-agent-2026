"""Offline deterministic tests for safety_intent & hazard consumption in policy/loop."""
from __future__ import annotations

import dataclasses
import time
import unittest
from typing import Any, Iterator
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import GOAL_MAP, CampaignPlanner, LoopConfig, MainLoop, RulePlanner, reset_world_memo
from mcagent.runtime import Replan, RuntimeConfig, Safety, State
from mcagent.skills import Param, Skill, rec
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.escape import _flee_hostile
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import CountingExecutor, GridWorld, drive
from mcagent.skills.world_memo import memo_for


class _MockEmergencyEscape(Skill):
    name = "emergency_escape"
    description = "Mock emergency escape skill"
    params = {
        "intent": Param(str, "escape intent", choices=("flee", "douse", "surface"), default="flee"),
    }
    goal = "safety:{intent}"
    cooldown_s = 5.0
    verified = "offline"

    def run(self, ex: Any, state: State) -> Iterator[dict]:
        yield rec("move_to", ex.move_to(pos=[8.5, 64.0, 0.5], rng=1), intent=self.args["intent"])


class _MockEmergencyEscapeLive(_MockEmergencyEscape):
    verified = "live"


class _MockScoutIsland(Skill):
    name = "scout_island"
    description = "Mock scout island fallback"
    params = {"radius": Param(int, "scan radius", default=32, min=12, max=64)}
    goal = "explore:island"
    cooldown_s = 12.0
    verified = "offline"

    def run(self, ex: Any, state: State) -> Iterator[dict]:
        yield rec("move_to", ex.move_to(pos=[4.5, 64.0, 0.5], rng=1), radius=self.args["radius"])


class _MockScoutIslandLive(_MockScoutIsland):
    verified = "live"


class _MockGatherWood(Skill):
    name = "gather_wood"
    description = "Mock gather wood normal skill"
    params = {"count": Param(int, "log count", default=3, min=1, max=16)}
    goal = "acq:wood"
    cooldown_s = 20.0
    verified = "offline"

    def run(self, ex: Any, state: State) -> Iterator[dict]:
        yield rec("dig", ex.dig((1, 64, 0)), count=self.args["count"])


class _MockGatherWoodLive(_MockGatherWood):
    verified = "live"


class _MockCraftGear(Skill):
    name = "craft_gear"
    description = "Mock craft gear skill"
    params = {"item": Param(str, "item", default="wooden_pickaxe")}
    goal = "craft:{item}"
    cooldown_s = 10.0
    verified = "offline"

    def run(self, ex: Any, state: State) -> Iterator[dict]:
        yield rec("craft", ex.craft(self.args["item"], 1), item=self.args["item"])


class _ForbiddenLLM:
    """Mock LLM client that fails the test if any LLM call is attempted."""

    def __init__(self) -> None:
        self.calls = 0
        self.stats = {"prompt_tokens": 0, "completion_tokens": 0}

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("LLM.chat should not be called during safety escape")

    def ask_json(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("LLM.ask_json should not be called during safety escape")


class _LoopMockClient(GridWorld):
    def __init__(self, pos=(0.5, 64.0, 0.5), blocks=None, items=None) -> None:
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.wait_ready_calls = 0

    def wait_ready(self, timeout: float = 120) -> dict:
        self.wait_ready_calls += 1
        return self.status()

    def advancements(self, status: str = "completed", include_recipes: bool = False) -> dict:
        return {"advancements": []}



class _PinnedCreeperTunnel(_LoopMockClient):
    def __init__(self) -> None:
        blocks = {
            (x, y, z): "stone"
            for x in range(-9, 8) for y in range(32, 36) for z in range(-1, 2)
            if y in (32, 35) or z != 0 or x == 7
        }
        super().__init__(pos=(0.5, 33.1, 0.5), blocks=blocks)
        self.st.update(
            nearest_hostile={"id": 1, "name": "creeper", "dist": 7.7, "pos": [-7.2, 33.1, 0.5]},
            on_ground=False,
        )

    def control(self, **keys: Any) -> dict:
        self.calls.append(("control", keys))
        return {"pos": list(self.st["pos"]), "moved": 0, "on_ground": False}

    def move_to(self, *args, rng=1, **kwargs) -> dict:
        if rng == 2:
            raise ApiError("path_not_found", "tunnel ends at a wall")
        result = super().move_to(*args, rng=rng, **kwargs)
        self.st.pop("nearest_hostile", None)
        return result

class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _make_state(**status_overrides: Any) -> State:
    cfg = dataclasses.replace(RuntimeConfig.load(), status_ttl_s=0.0)
    state = State(cfg)
    st = {
        "ready": True,
        "alive": True,
        "health": 20,
        "food": 20,
        "oxygen": 20,
        "pos": [0.5, 64.0, 0.5],
        "on_ground": True,
        "in_water": False,
        "submerged": False,
        "in_lava": False,
        "on_fire": False,
        "dimension": "overworld",
        "time_of_day": 1000,
    }
    st.update(status_overrides)
    state.set_status(st)
    state.set_inventory({"items": []})
    return state


def _make_registry(
    *,
    escape_cls: type[Skill] | None = _MockEmergencyEscape,
    scout_cls: type[Skill] | None = _MockScoutIsland,
    gather_cls: type[Skill] | None = _MockGatherWood,
) -> dict[str, type[Skill]]:
    reg: dict[str, type[Skill]] = {"craft_gear": _MockCraftGear}
    if escape_cls is not None:
        reg["emergency_escape"] = escape_cls
    if scout_cls is not None:
        reg["scout_island"] = scout_cls
    if gather_cls is not None:
        reg["gather_wood"] = gather_cls
    return reg


class TestSafetyIntentConsumption(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def test_consumes_dict_and_str_intents_via_rule_and_campaign_planner(self) -> None:
        reg = _make_registry()
        cases = [
            ({"kind": "flee", "why": "zombie 3m", "severity": "soft"}, "flee"),
            ({"kind": "douse", "why": "着火", "severity": "soft"}, "douse"),
            ({"kind": "surface", "why": "氧气 5", "severity": "urgent"}, "surface"),
            ({"kind": "escape_lava", "why": "在岩浆里", "severity": "urgent"}, "douse"),
            ("flee", "flee"),
            ("escape_lava", "douse"),
        ]
        for raw_intent, expected_intent in cases:
            with self.subTest(raw_intent=raw_intent):
                state = _make_state(submerged=expected_intent == "surface")
                state.safety_intent = raw_intent
                rule_planner = RulePlanner(registry=reg, min_verified="offline")
                dec_rule = rule_planner.choose(state)
                self.assertIsNotNone(dec_rule.skill)
                self.assertEqual(dec_rule.skill.name, "emergency_escape")
                self.assertEqual(dec_rule.skill.args["intent"], expected_intent)
                self.assertTrue(dec_rule.safety_escape)

                camp_planner = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg)
                dec_camp = camp_planner.select(state, [])
                self.assertIsNotNone(dec_camp.skill)
                self.assertEqual(dec_camp.skill.name, "emergency_escape")
                self.assertEqual(dec_camp.skill.args["intent"], expected_intent)
                self.assertTrue(dec_camp.safety_escape)

    def test_min_verified_live_rejects_offline_emergency_escape_and_falls_back(self) -> None:
        # Case 1: emergency_escape is offline, scout_island is live -> falls back to scout_island
        reg_with_live_scout = _make_registry(
            escape_cls=_MockEmergencyEscape,
            scout_cls=_MockScoutIslandLive,
            gather_cls=_MockGatherWoodLive,
        )
        state = _make_state()
        state.set_safety_intent({"kind": "flee", "why": "zombie 3m", "severity": "soft"})

        rule_planner = RulePlanner(registry=reg_with_live_scout, min_verified="live")
        dec_rule = rule_planner.choose(state)
        self.assertIsNotNone(dec_rule.skill)
        self.assertEqual(dec_rule.skill.name, "scout_island")
        self.assertEqual(dec_rule.skill.args["radius"], 24)
        self.assertTrue(dec_rule.safety_escape)

        camp_planner = CampaignPlanner(mode="campaign", strategy="rule", min_verified="live", registry=reg_with_live_scout)
        dec_camp = camp_planner.select(state, [])
        self.assertIsNotNone(dec_camp.skill)
        self.assertEqual(dec_camp.skill.name, "scout_island")
        self.assertTrue(dec_camp.safety_escape)

        # Case 2: both emergency_escape and scout_island are offline -> does NOT dispatch unverified skill
        reg_all_offline = _make_registry(
            escape_cls=_MockEmergencyEscape,
            scout_cls=_MockScoutIsland,
            gather_cls=_MockGatherWood,
        )
        rule_offline = RulePlanner(registry=reg_all_offline, min_verified="live")
        dec_idle = rule_offline.choose(state)
        self.assertIsNone(dec_idle.skill)
        self.assertEqual(dec_idle.source, "idle")
        self.assertFalse(dec_idle.safety_escape)

    def test_close_hurt_receipt_blocks_with_lagging_status_then_releases_on_fresh_status(self) -> None:
        clock = _FakeClock()
        planner = CampaignPlanner(strategy="rule", registry=_make_registry(), clock=clock)
        with patch("mcagent.loop.policy.time.monotonic", clock), patch("mcagent.skills.base.time.time", clock):
            state = _make_state(health=10, food=16)
            _COOLDOWN.update({"safety:flee": clock() + 5, "explore:island": clock() + 12})
            planner.record_close_hurt_receipt(state, {
                "nearest_hostile": {"name": "spider", "dist": 1.4}, "health": 8,
            })
            wait = planner.select(state, [])
            self.assertIsNone(wait.skill)
            self.assertTrue(wait.safety_escape)
            self.assertFalse(wait.cooldown_blocked)

            clock.sleep(0.25)
            state.set_status({**state.st, "health": 8, "nearest_hostile": None})
            self.assertEqual(planner.select(state, []).skill.name, "gather_wood")

    def test_loss_after_escape_dispatch_allows_only_one_retry_above_critical_hp(self) -> None:
        clock = _FakeClock()
        state = _make_state(health=12, food=16, nearest_hostile={"name": "spider", "dist": 2})
        planner = RulePlanner(registry=_make_registry(), clock=clock)
        with patch("mcagent.skills.base.time.time", clock):
            first = planner.choose(state)
            self.assertEqual(first.skill.name, "emergency_escape")
            first.skill.mark_failed()
            _MockScoutIsland().mark_failed()
            self.assertIsNone(planner.choose(state).skill)

            state.set_status({**state.st, "health": 10})
            retry = planner.choose(state)
            self.assertEqual(retry.skill.name, "emergency_escape")
            self.assertIsNot(first.skill, retry.skill)
            retry.skill.mark_failed()
            state.set_status({**state.st, "health": 4})
            self.assertIsNone(planner.choose(state).skill)

    def test_narrow_registry_without_emergency_escape_falls_back_to_scout_island(self) -> None:
        reg_no_escape = _make_registry(escape_cls=None, scout_cls=_MockScoutIsland, gather_cls=_MockGatherWood)
        for raw_intent, expected_radius in (
            ({"kind": "flee", "why": "skeleton 4m", "severity": "soft"}, 24),
            ({"kind": "douse", "why": "on_fire", "severity": "soft"}, 16),
            ({"kind": "escape_lava", "why": "in_lava", "severity": "urgent"}, 16),
        ):
            with self.subTest(raw_intent=raw_intent):
                state = _make_state()
                state.set_safety_intent(raw_intent)
                rule_dec = RulePlanner(registry=reg_no_escape, min_verified="offline").choose(state)
                self.assertIsNotNone(rule_dec.skill)
                self.assertEqual(rule_dec.skill.name, "scout_island")
                self.assertEqual(rule_dec.skill.args["radius"], expected_radius)
                self.assertTrue(rule_dec.safety_escape)

                camp_dec = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg_no_escape).select(state, [])
                self.assertIsNotNone(camp_dec.skill)
                self.assertEqual(camp_dec.skill.name, "scout_island")
                self.assertEqual(camp_dec.skill.args["radius"], expected_radius)
                self.assertTrue(camp_dec.safety_escape)

    def test_submerged_without_emergency_escape_waits_instead_of_scouting(self) -> None:
        registry = _make_registry(escape_cls=None, scout_cls=_MockScoutIsland, gather_cls=_MockGatherWood)
        state = _make_state(in_water=True, submerged=True, oxygen=6)
        rule = RulePlanner(registry=registry, min_verified="offline")
        campaign = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=registry)
        for decision in (rule.choose(state), campaign.select(state, [])):
            self.assertIsNone(decision.skill)
            self.assertTrue(decision.safety_escape)
            self.assertIn("物理险情未解除", decision.reason)


class TestDirectPhysicalHazards(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def test_direct_hazards_trigger_escape_even_when_safety_intent_is_none(self) -> None:
        def water_at_head(_):
            return {"name": "water"}

        reg = _make_registry()
        hazard_cases = [
            ({"in_water": True, "submerged": True, "oxygen": 20}, "surface"),
            ({"in_water": True, "oxygen": 6}, "surface"),
            ({"in_lava": True}, "douse"),
            ({"on_fire": True, "in_water": False}, "douse"),
        ]
        for overrides, expected_intent in hazard_cases:
            with self.subTest(overrides=overrides):
                state = _make_state(**overrides)
                self.assertIsNone(state.safety_intent)

                dec_rule = RulePlanner(registry=reg, min_verified="offline", read_block=water_at_head).choose(state)
                self.assertIsNotNone(dec_rule.skill)
                self.assertEqual(dec_rule.skill.name, "emergency_escape")
                self.assertEqual(dec_rule.skill.args["intent"], expected_intent)
                self.assertTrue(dec_rule.safety_escape)

                dec_camp = CampaignPlanner(
                    mode="campaign", strategy="rule", min_verified="offline", registry=reg, read_block=water_at_head,
                ).select(state, [])
                self.assertIsNotNone(dec_camp.skill)
                self.assertEqual(dec_camp.skill.name, "emergency_escape")
                self.assertEqual(dec_camp.skill.args["intent"], expected_intent)
                self.assertTrue(dec_camp.safety_escape)

    def test_cooling_escape_and_scout_block_gathering_until_physical_hazard_clears(self) -> None:
        for hazard in (
            {"in_water": True, "submerged": True, "oxygen": -1},
            {"submerged": True},
            {"in_lava": True},
            {"in_water": True, "oxygen": 6},
        ):
            with self.subTest(hazard=hazard):
                clock = _FakeClock()
                registry = _make_registry(escape_cls=EmergencyEscape)
                planner = RulePlanner(
                    registry=registry, min_verified="offline", clock=clock, read_block=lambda _: {"name": "water"},
                )
                with patch("mcagent.skills.base.time.time", clock):
                    state = _make_state(health=14, food=16, **hazard)
                    EmergencyEscape(intent="surface").mark_failed(cooldown_s=12)
                    EmergencyEscape(intent="douse").mark_failed(cooldown_s=12)
                    _MockScoutIsland().mark_failed()

                    for hp in (14, 12, 10):
                        state.set_status({**state.st, "health": hp})
                        choice = planner.choose(state)
                        self.assertIsNone(choice.skill)
                        self.assertTrue(choice.safety_escape)
                        clock.sleep(0.25)

                    state.set_status({**state.st, "in_water": False, "submerged": False, "in_lava": False,
                                      "oxygen": 20})
                    self.assertEqual(planner.choose(state).skill.name, "gather_wood")

    def test_oxygen_without_current_drowning_evidence_does_not_block_gathering(self) -> None:
        reg = _make_registry()
        for overrides in (
            {"in_water": True, "oxygen": 16},
            {"in_water": True, "oxygen": 7},
            {"in_water": True, "oxygen": 6},
            {"in_water": False, "oxygen": 4},
            {"in_water": True, "on_fire": True, "oxygen": 20},
        ):
            with self.subTest(overrides=overrides):
                state = _make_state(**overrides)
                self.assertIsNone(state.safety_intent)

                dec_rule = RulePlanner(registry=reg, min_verified="offline").choose(state)
                self.assertIsNotNone(dec_rule.skill)
                self.assertEqual(dec_rule.skill.name, "gather_wood")
                self.assertFalse(dec_rule.safety_escape)

                dec_camp = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg).select(state, [])
                self.assertIsNotNone(dec_camp.skill)
                self.assertEqual(dec_camp.skill.name, "gather_wood")
                self.assertFalse(dec_camp.safety_escape)


class TestEndermanProximity(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(_COOLDOWN.clear)
        self.mob = {"id": 73, "name": "minecraft:enderman", "type": "hostile", "dist": 6.7}
        self.state = _make_state(nearest_hostile=self.mob)
        self.rules = RulePlanner(registry=_make_registry(), min_verified="offline")
        self.safety = Safety(self.state.config)
        self.client = GridWorld()
        self.state.drain(self.client)

    def _hurt(self, *, age=0, **details):
        event = {
            "seq": 1, "type": "hurt", "t": int((time.time() - age) * 1000), "damage": 2,
            "likely_attacker": self.mob, **details,
        }
        with patch.object(self.client, "events", return_value={"last_seq": 1, "events": [event]}):
            self.state.drain(self.client)

    def _loop(self):
        return MainLoop(self.client, self.state, CountingExecutor(self.client, self.state), self.rules,
                        config=LoopConfig(enable_roadside_scan=True), log=lambda _: None)

    def _flee(self):
        return next((h for h in self.safety.hazards(self.state) if h["kind"] == "flee"), None)

    def test_unconfirmed_enderman_does_not_preempt_wood(self):
        self.assertIsNone(self._flee())
        decision = self.rules.choose(self.state)
        self.assertEqual(decision.skill.name, "gather_wood")
        self.assertFalse(decision.safety_escape)

    def test_matching_source_entity_enables_normal_distance_flee(self):
        self._hurt(source="mob_attack", source_entity={"id": 73, "name": "enderman"})
        self.assertEqual(self._flee()["dist"], 6.7)
        self.assertIn("距离 6.7", self._flee()["why"])
        decision = self.rules.choose(self.state)
        self.assertEqual(decision.skill.name, "emergency_escape")
        self.assertEqual(decision.skill.args["intent"], "flee")
        self.assertIn("enderman", decision.reason)

    def test_unknown_hurt_still_flees_without_naming_likely_enderman(self):
        self._hurt()
        flee = self._flee()
        self.assertTrue(flee["hurt_triggered"])
        self.assertEqual(flee["hostile"], "hostile")
        self.assertNotIn("enderman", flee["why"])
        decision = self.rules.choose(self.state)
        self.assertEqual(decision.skill.name, "emergency_escape")
        self.assertTrue(decision.safety_escape)
        self.assertNotIn("enderman", decision.reason)

    def test_action_hurt_receipt_without_event_keeps_generic_flee(self):
        self._loop()._maybe_set_hurt_flee_intent("gather_wood", {"cause": "hurt", "nearest_hostile": self.mob})
        self.assertEqual(self.state.safety_intent["kind"], "flee")
        self.assertEqual(self.state.safety_intent["hostile"], "hostile")

    def test_fall_does_not_turn_likely_enderman_into_attacker(self):
        self._hurt(source="fall")
        self.assertIsNone(self._flee())

    def test_wrong_id_stale_or_previous_dimension_hurt_cannot_prove_proximity(self):
        for case in ("wrong_id", "stale", "dimension", "respawn"):
            with self.subTest(case=case):
                self.state = _make_state(nearest_hostile=self.mob)
                self.state.drain(self.client)
                self._hurt(
                    age=11 if case == "stale" else 0, source="mob_attack",
                    source_entity={"id": 74 if case == "wrong_id" else 73, "name": "enderman"},
                )
                if case == "dimension":
                    self.state.set_status(dict(self.state.st, dimension="the_nether"))
                elif case == "respawn":
                    self.state.set_status(dict(self.state.st, alive=False))
                    self.state.set_status(dict(self.state.st, alive=True))
                flee = self._flee()
                self.assertTrue(flee is None or flee.get("hurt_triggered"), flee)

    def test_existing_entity_scan_exposes_urgent_creeper_behind_enderman(self):
        self.state.set_status(dict(self.state.st, pos=[0.5, 54.0, 0.5],
                                   nearest_hostile=dict(self.mob, dist=2.0)))
        scan = [
            dict(self.mob, pos=[2.5, 54.0, 0.5]),
            {"id": 75, "name": "zombie", "type": "hostile", "pos": [4.5, 54.0, 0.5]},
            {"id": 76, "name": "creeper", "type": "hostile", "pos": [7.5, 54.0, 0.5]},
        ]
        loop = self._loop()
        with patch.object(self.client, "get_entities", create=True, return_value={"entities": scan}) as read:
            loop._maybe_roadside_scan(force=True)
        self.assertEqual((self._flee()["hostile"], self._flee()["severity"]), ("creeper", "urgent"))
        decision = self.rules.choose(self.state)
        self.assertEqual(decision.skill.name, "emergency_escape")
        self.assertIn("creeper", decision.reason)
        read.assert_called_once()
        with patch.object(self.client, "get_entities", create=True, return_value={"entities": scan[:1]}):
            loop._maybe_roadside_scan(force=True)
        self.assertIsNone(self._flee())


class TestPriorityAndStrategyPreemption(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def test_safe_mode_stays_above_soft_flee_intent(self) -> None:
        reg = _make_registry()
        state = _make_state()
        state.safe_mode_until = time.monotonic() + 60.0
        state.set_safety_intent({"kind": "flee", "why": "zombie 3m", "severity": "soft"})

        rule_dec = RulePlanner(registry=reg, min_verified="offline").choose(state)
        self.assertIsNone(rule_dec.skill)
        self.assertEqual(rule_dec.source, "idle")
        self.assertFalse(rule_dec.safety_escape)
        self.assertIn("safe_mode", rule_dec.reason)

        for strat, use_llm in (("legacy", False), ("rule", False), ("llm", False), ("rule", True)):
            with self.subTest(strategy=strat, use_llm=use_llm):
                llm = _ForbiddenLLM() if (strat == "llm" or use_llm) else None
                planner = CampaignPlanner(
                    mode="campaign",
                    strategy=strat,
                    use_llm=use_llm,
                    llm=llm,
                    require_iron=False,
                    min_verified="offline",
                    registry=reg,
                )
                dec = planner.select(state, [])
                self.assertIsNone(dec.skill)
                self.assertEqual(dec.source, "idle")
                self.assertFalse(dec.safety_escape)
                if llm is not None:
                    self.assertEqual(llm.calls, 0)

    def test_safety_intent_preempts_normal_goals_across_all_strategies_without_llm(self) -> None:
        reg = _make_registry()
        for strat, use_llm in (("legacy", False), ("rule", False), ("llm", False), ("rule", True)):
            with self.subTest(strategy=strat, use_llm=use_llm):
                state = _make_state()
                llm = _ForbiddenLLM() if (strat == "llm" or use_llm) else None
                planner = CampaignPlanner(
                    mode="campaign",
                    strategy=strat,
                    use_llm=use_llm,
                    llm=llm,
                    require_iron=False,
                    min_verified="offline",
                    registry=reg,
                )

                # Normal state selects normal goal first (when not calling LLM in legacy/rule)
                if strat in ("legacy", "rule") and not use_llm:
                    normal_dec = planner.select(state, [])
                    self.assertIsNotNone(normal_dec.skill)
                    self.assertEqual(normal_dec.skill.name, "gather_wood")
                    self.assertFalse(normal_dec.safety_escape)

                # Safety intent preempts immediately across all strategies, with 0 LLM calls
                state.set_safety_intent({"kind": "flee", "why": "zombie 3m", "severity": "soft"})
                esc_dec = planner.select(state, [])
                self.assertIsNotNone(esc_dec.skill)
                self.assertEqual(esc_dec.skill.name, "emergency_escape")
                self.assertEqual(esc_dec.skill.args["intent"], "flee")
                self.assertTrue(esc_dec.safety_escape)
                if llm is not None:
                    self.assertEqual(llm.calls, 0)

    def test_pinned_zombie_blocks_rule_and_async_objective_expansion(self) -> None:
        for strategy in ("rule", "llm"):
            with self.subTest(strategy=strategy):
                llm = _ForbiddenLLM() if strategy == "llm" else None
                planner = CampaignPlanner(strategy=strategy, llm=llm, registry=_make_registry())
                _COOLDOWN.clear()
                state = _make_state(health=10, food=16, nearest_hostile={"name": "zombie", "dist": 1.2})
                _MockEmergencyEscape().mark_failed()
                _MockScoutIsland().mark_failed()
                for hp in (10, 5):
                    state.set_status({**state.st, "health": hp})
                    wait = planner.select(state, [])
                    self.assertIsNone(wait.skill)
                    self.assertTrue(wait.safety_escape)
                    self.assertFalse(wait.cooldown_blocked)
                if llm is not None:
                    self.assertEqual(llm.calls, 0)


class TestMainLoopSafetyIntentAck(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def test_mob_relog_backoff_after_empty_phantom_scan(self) -> None:
        for first, second, move_chunk, suppressed in (
            ("phantom", "phantom", False, True),
            ("phantom", "phantom", True, False),
            ("phantom", "skeleton", False, False),
            ("skeleton", "skeleton", False, False),
        ):
            with self.subTest(first=first, second=second, move_chunk=move_chunk):
                clock = _FakeClock()
                landing = [16.0, 64.0, 0.5]  # 7.5 blocks to spawn, across a chunk boundary.

                class RelogWorld(_LoopMockClient):
                    def get_entities(self, radius=32, types=None):
                        mob = self.st.get("nearest_hostile")
                        return {"entities": [mob] if mob else []}

                    def disconnect(self):
                        self.calls.append(("disconnect", {}))
                        self.st["ready"] = False

                    def ensure_connected(self, *, min_interval_s):
                        clock.sleep(min_interval_s)
                        self.st["ready"] = True
                        self.st.pop("nearest_hostile", None)
                        if self.calls.count(("disconnect", {})) == 1:
                            self.st["pos"] = landing

                client = RelogWorld(pos=(8.5, 64.0, 0.5), items={"oak_log": 1})
                client.st.update(dimension="overworld", is_day=False)
                ex, state = client.session()
                memo_for(state).set_spawn(landing)
                planner = CampaignPlanner(strategy="rule", registry=_make_registry(), clock=clock)
                loop = MainLoop(client, state, ex, planner, clock=clock, sleep=clock.sleep, log=lambda *_: None,
                                config=LoopConfig(enable_monitor=False, enable_mob_relog=True))

                def attempt(threat):
                    x, y, z = client.st["pos"]
                    client.st["nearest_hostile"] = {
                        "id": 1, "type": "hostile", "name": threat, "dist": 3.0, "pos": [x + 3, y, z],
                    }
                    state.set_status(client.status())
                    loop._mark_relog_escape_failure()
                    return loop._maybe_relog_clear_hostiles()

                self.assertTrue(attempt(first))
                ready_at = clock()
                if move_chunk:
                    client.st["pos"] = [landing[0] + 16, *landing[1:]]
                clock.now = ready_at + 53.0  # 84 seconds after the first disconnect.
                if suppressed:
                    for age in (53.0, 299.99):
                        clock.now = ready_at + age
                        self.assertFalse(attempt(second))
                        self.assertEqual(client.calls.count(("disconnect", {})), 1)
                        self.assertEqual(client.calls.count(("stop", {})), 1)
                    clock.now = ready_at + 300.0
                self.assertTrue(attempt(second))
                self.assertEqual(client.calls.count(("disconnect", {})), 2)

    def test_mainloop_executes_escape_once_clears_intent_and_resumes_normal_goal(self) -> None:
        executed: list[tuple[str, dict[str, Any]]] = []

        class _TrackedEscape(_MockEmergencyEscape):
            def run(self, ex: Any, state: State) -> Iterator[dict]:
                executed.append((self.name, dict(self.args)))
                yield from super().run(ex, state)

        class _TrackedGather(_MockGatherWood):
            def run(self, ex: Any, state: State) -> Iterator[dict]:
                executed.append((self.name, dict(self.args)))
                yield from super().run(ex, state)

        reg = _make_registry(escape_cls=_TrackedEscape, gather_cls=_TrackedGather)
        client = _LoopMockClient(blocks={(1, 64, 0): "oak_log"})
        clock = _FakeClock()
        cfg = dataclasses.replace(RuntimeConfig.load(), status_ttl_s=0.0)
        state = State(cfg)
        state.set_safety_intent({"kind": "flee", "why": "zombie 3m", "severity": "soft"})

        ex = CountingExecutor(client, state)
        planner = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg, clock=clock)
        loop_cfg = LoopConfig(
            mode="campaign",
            max_steps=3,
            idle_sleep_s=0.0,
            enable_monitor=False,
            respawn_poll_s=0.001,
            respawn_timeout_s=0.05,
        )
        loop = MainLoop(
            client,
            state,
            ex,
            planner,
            config=loop_cfg,
            log=lambda *_: None,
            sleep=clock.sleep,
            clock=clock,
        )
        res = loop.run()

        self.assertEqual(res.stop_reason, "max_steps_reached")
        self.assertGreaterEqual(res.skills_completed, 2)
        self.assertEqual(executed[0], ("emergency_escape", {"intent": "flee"}))
        self.assertEqual(executed[1], ("gather_wood", GOAL_MAP["prep_wood"].args_dict))
        self.assertEqual(sum(1 for name, _ in executed if name == "emergency_escape"), 1)
        self.assertIsNone(state.safety_intent)

    def test_pinned_flee_replans_into_scout_without_acknowledging_failure(self) -> None:
        clock = _FakeClock()

        class PinnedEscapeWorld(_LoopMockClient):
            def control(self, **keys: Any) -> dict:
                clock.sleep(keys["ms"] / 1000)
                return {"pos": list(self.st["pos"]), "moved": 0, "on_ground": False}

            def move_to(self, *args, rng=1, **kwargs) -> dict:
                if rng == 2:
                    clock.sleep(2.0)
                    raise ApiError("timeout", "Read timed out")
                result = super().move_to(*args, rng=rng, **kwargs)
                self.st.pop("nearest_hostile", None)
                return result

        client = PinnedEscapeWorld(blocks={(x, 63, z): "stone" for x in range(-5, 6) for z in range(-5, 6)})
        client.st.update(
            nearest_hostile={"id": 1, "name": "enderman", "dist": 1.6, "pos": [0.5, 65.0, 1.75]},
            dimension="overworld",
            on_ground=False,
        )
        state = State(dataclasses.replace(RuntimeConfig(), status_ttl_s=0.0))
        state.set_status(client.status())
        state.drain(client)
        event = {"seq": 1, "type": "hurt", "source": "mob_attack", "damage": 2,
                 "source_entity": {"id": 1, "name": "enderman"}}
        with patch.object(client, "events", return_value={"last_seq": 1, "events": [event]}):
            state.drain(client)
        state.set_safety_intent({"kind": "flee", "why": "monitor: enderman 距离 1.6", "severity": "soft"})
        ex = CountingExecutor(client, state)
        planner = CampaignPlanner(
            mode="campaign", strategy="rule", min_verified="offline",
            registry=_make_registry(escape_cls=EmergencyEscape),
        )
        logs = []
        loop = MainLoop(
            client, state, ex, planner,
            config=LoopConfig(max_steps=20, idle_sleep_s=0, enable_monitor=False, enable_roadside_scan=False),
            log=logs.append,
            clock=clock, sleep=clock.sleep,
        )
        with patch("mcagent.skills.base.time.time", return_value=1000.0):
            res = loop.run()
        self.assertEqual(res.skills_replan, 1)
        self.assertIn("control", ex.acts)
        self.assertTrue(any("敌对生物仍处于近战威胁距离" in line for line in logs))
        self.assertTrue(any(
            "<scout_island:explore:island>" in line and "安全意图兜底脱险 (flee: monitor:" in line
            for line in logs
        ))

    def test_pinned_creeper_in_trigger_range_replans_into_scout(self) -> None:
        clock = _FakeClock()

        class TimedPinnedCreeper(_PinnedCreeperTunnel):
            def control(self, **keys: Any) -> dict:
                clock.sleep(keys["ms"] / 1000)
                return super().control(**keys)

            def move_to(self, *args, rng=1, **kwargs) -> dict:
                if rng == 2:
                    clock.sleep(1.0)
                return super().move_to(*args, rng=rng, **kwargs)

        client = TimedPinnedCreeper()
        ex, state = client.session()
        planner = CampaignPlanner(
            mode="campaign", strategy="rule", min_verified="offline",
            registry=_make_registry(escape_cls=EmergencyEscape),
        )
        logs = []
        loop = MainLoop(
            client, state, ex, planner,
            config=LoopConfig(max_steps=20, idle_sleep_s=0, enable_monitor=False, enable_roadside_scan=False),
            log=logs.append,
            clock=clock, sleep=clock.sleep,
        )
        with patch("mcagent.skills.base.time.time", return_value=1000.0):
            res = loop.run()

        self.assertTrue(any(op == "control" and req["ms"] == 800 for op, req in client.calls))
        self.assertEqual(res.skills_replan, 1)
        self.assertTrue(any(
            "<scout_island:explore:island>" in line and "安全意图兜底脱险 (flee:" in line
            for line in logs
        ))

    def test_flee_primitive_rejects_pinned_creeper(self) -> None:
        ex, state = _PinnedCreeperTunnel().session()
        escaped = []

        def capture_flee():
            escaped.append((yield from _flee_hostile(ex, state)))

        steps = drive(capture_flee(), ex)
        self.assertIn("path_not_found", [step.get("error_code") for step in steps])
        self.assertIn(800, [step.get("ms") for step in steps if step["op"] == "control"])
        self.assertEqual(escaped, [False])

    def test_pinned_spider_blocks_work_until_distance_or_cooldown_changes(self) -> None:
        for release in ("distance", "cooldown"):
            with self.subTest(release=release):
                _COOLDOWN.clear()
                clock = _FakeClock()
                started = []
                waits = []
                spider = {"id": 1, "name": "creeper", "dist": 2.2}

                class PinnedWorld(_LoopMockClient):
                    def move_to(self, *args, **kwargs):
                        if started[-1] == "scout_island":
                            spider["dist"] = 1.4
                            self.st["health"] = 2
                            raise ApiError("interrupted", "Action move_to interrupted by hurt", {
                                "cause": "hurt", "health": 2, "nearest_hostile": dict(spider),
                            })
                        if clock() >= 1005:
                            self.st["nearest_hostile"] = {**spider, "dist": 20}
                        else:
                            spider["dist"] = 1.2 if self.st["health"] > 4 else spider["dist"]
                            self.st["health"] = min(self.st["health"], 4)
                        return {"pos": self.st["pos"], "health": self.st["health"]}

                    def dig(self, *args, **kwargs):
                        assert self.st["nearest_hostile"]["dist"] > 6, "ordinary work started with the spider still in range"
                        return super().dig(*args, **kwargs)

                class PinnedEscape(_MockEmergencyEscape):
                    def run(self, ex, state):
                        started.append(self.name)
                        yield from super().run(ex, state)
                        if state.refresh_status(ex.client, max_age_s=0)["nearest_hostile"]["dist"] <= 6:
                            clock.sleep(1.0)  # This case exercises dispatch after an ordinary cooldown.
                            raise Replan("脱离未完成：敌对生物仍处于近战威胁距离")

                class InterruptedScout(_MockScoutIsland):
                    def run(self, ex, state):
                        started.append(self.name)
                        yield from super().run(ex, state)

                class ResumeWood(_MockGatherWood):
                    def run(self, ex, state):
                        started.append(self.name)
                        yield from super().run(ex, state)

                client = PinnedWorld(blocks={(1, 64, 0): "oak_log"})
                client.st.update(health=6, food=16, nearest_hostile=spider, time_of_day=1000)
                state = State(dataclasses.replace(RuntimeConfig(), status_ttl_s=60.0))
                planner = CampaignPlanner(
                    strategy="rule",
                    registry=_make_registry(escape_cls=PinnedEscape, scout_cls=InterruptedScout, gather_cls=ResumeWood),
                    clock=clock,
                )

                def sleep(seconds):
                    self.assertGreaterEqual(seconds, 0.2)
                    self.assertLessEqual(seconds, 0.3)
                    waits.append(seconds)
                    clock.sleep(seconds)
                    if release == "distance" and len(waits) == 3:
                        client.st["nearest_hostile"] = {**spider, "dist": 20}

                loop = MainLoop(
                    client, state, CountingExecutor(client, state), planner,
                    config=LoopConfig(max_steps=4 if release == "cooldown" else 3, max_seconds=8,
                                      idle_sleep_s=10, enable_monitor=False, enable_mob_relog=False,
                                      enable_roadside_scan=False),
                    clock=clock, sleep=sleep, log=lambda *_: None,
                )
                with patch("mcagent.loop.engine.time.monotonic", clock), patch("mcagent.skills.base.time.time", clock):
                    result = loop.run()

                self.assertEqual(result.stop_reason, "max_steps_reached")
                expected = ["emergency_escape", "scout_island", "emergency_escape"]
                if release == "cooldown":
                    expected.append("emergency_escape")
                self.assertEqual(started, [*expected, "gather_wood"])
                self.assertFalse(loop.failure_escalations)
                self.assertGreaterEqual(len(waits), 3)

    def test_zero_hp_receipt_or_status_blocks_work_until_respawn(self) -> None:
        for death_evidence in ("status", "receipt", "partial"):
            with self.subTest(death_evidence=death_evidence):
                _COOLDOWN.clear()
                clock = _FakeClock()
                start = clock()
                events_delivered = []

                class RespawnWorld(_LoopMockClient):
                    hit = False

                    def move_to(self, *args, **kwargs):
                        self.hit = True
                        if death_evidence == "partial":
                            return {"interrupted_by": "hurt", "health": 0, "pos": self.st["pos"]}
                        if death_evidence == "status":
                            self.st["health"] = 0
                        raise ApiError("interrupted", "Action move_to interrupted by hurt", {
                            "cause": "hurt", "health": 2 if death_evidence == "status" else 0,
                            "nearest_hostile": self.st["nearest_hostile"],
                        })

                    def status(self, **kwargs):
                        if self.hit and clock() >= start + 0.3:
                            self.st.update(health=20, nearest_hostile=None)
                        return super().status(**kwargs)

                    def events(self, since=0, limit=100):
                        if death_evidence != "status" and self.hit and clock() >= start + 0.3 and since == 0:
                            events_delivered.append(clock())
                            return {"events": [{"type": "death", "seq": 1}, {"type": "spawn", "seq": 2}], "last_seq": 2}
                        return super().events(since, limit)

                client = RespawnWorld(blocks={(1, 64, 0): "oak_log"})
                client.st.update(health=2, food=16, nearest_hostile={"name": "spider", "dist": 1.4})
                state = State(dataclasses.replace(RuntimeConfig(), status_ttl_s=0.0))
                ex = CountingExecutor(client, state)
                planner = CampaignPlanner(strategy="rule", registry=_make_registry(), clock=clock)
                wood_started_at = []

                def log(line):
                    if "-> <gather_wood:" in line:
                        wood_started_at.append(clock())

                loop = MainLoop(
                    client, state, ex, planner,
                    config=LoopConfig(max_steps=2 if death_evidence == "partial" else 1,
                                      max_seconds=2, respawn_poll_s=0.1, respawn_timeout_s=1,
                                      enable_monitor=False, enable_mob_relog=False, enable_roadside_scan=False),
                    clock=clock, sleep=clock.sleep, log=log,
                )
                with patch("mcagent.loop.engine.time.monotonic", clock), patch("mcagent.skills.base.time.time", clock):
                    result = loop.run()

                self.assertEqual(result.deaths_recovered, 1)
                self.assertEqual(ex.acts, ["move_to", "dig"])
                self.assertEqual(len(wood_started_at), 1)
                self.assertGreaterEqual(wood_started_at[0], start + 0.3)
                if death_evidence != "status":
                    self.assertLessEqual(events_delivered[0], wood_started_at[0])

    def test_mainloop_replan_clears_resolved_hazard_intent(self) -> None:
        executed: list[tuple[str, dict[str, Any]]] = []

        class _ReplanEscape(_MockEmergencyEscape):
            def run(self, ex: Any, state: State) -> Iterator[dict]:
                executed.append((self.name, dict(self.args)))
                yield rec("move_to", ex.move_to(pos=[2.5, 64.0, 0.5], rng=1), intent=self.args["intent"])
                raise Replan("lava already cleared")

        class _TrackedGather(_MockGatherWood):
            def run(self, ex: Any, state: State) -> Iterator[dict]:
                executed.append((self.name, dict(self.args)))
                yield from super().run(ex, state)

        reg = _make_registry(escape_cls=_ReplanEscape, gather_cls=_TrackedGather)
        client = _LoopMockClient(blocks={(1, 64, 0): "oak_log"})
        clock = _FakeClock()
        cfg = dataclasses.replace(RuntimeConfig.load(), status_ttl_s=0.0)
        state = State(cfg)
        state.set_safety_intent({"kind": "escape_lava", "why": "in_lava", "severity": "urgent"})

        ex = CountingExecutor(client, state)
        planner = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg, clock=clock)
        loop_cfg = LoopConfig(
            mode="campaign",
            max_steps=2,
            idle_sleep_s=0.0,
            enable_monitor=False,
            respawn_poll_s=0.001,
            respawn_timeout_s=0.05,
        )
        loop = MainLoop(
            client,
            state,
            ex,
            planner,
            config=loop_cfg,
            log=lambda *_: None,
            sleep=clock.sleep,
            clock=clock,
        )
        res = loop.run()

        self.assertEqual(res.stop_reason, "max_steps_reached")
        self.assertEqual(executed[0], ("emergency_escape", {"intent": "douse"}))
        self.assertEqual(executed[1], ("gather_wood", GOAL_MAP["prep_wood"].args_dict))
        self.assertIsNone(state.safety_intent)


class TestSafetyIntentExpiration(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_world_memo()
        _COOLDOWN.clear()

    def test_expired_by_expires_at_is_cleared_and_ignored(self) -> None:
        reg = _make_registry()
        state = _make_state()
        state.set_safety_intent({
            "kind": "flee",
            "why": "stale zombie",
            "severity": "soft",
            "expires_at": 999.0,
        })

        with patch("mcagent.loop.policy.time.monotonic", return_value=1000.0):
            dec = RulePlanner(registry=reg, min_verified="offline").choose(state)
        self.assertIsNone(state.safety_intent)
        self.assertIsNotNone(dec.skill)
        self.assertEqual(dec.skill.name, "gather_wood")
        self.assertFalse(dec.safety_escape)

        state.set_safety_intent({
            "kind": "douse",
            "why": "stale fire",
            "severity": "soft",
            "expires_at": 1000.0,
        })
        with patch("mcagent.loop.policy.time.monotonic", return_value=1000.0):
            dec_camp = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg).select(state, [])
        self.assertIsNone(state.safety_intent)
        self.assertIsNotNone(dec_camp.skill)
        self.assertEqual(dec_camp.skill.name, "gather_wood")
        self.assertFalse(dec_camp.safety_escape)

    def test_expired_by_stale_at_over_15s_is_cleared_and_ignored(self) -> None:
        reg = _make_registry()
        state = _make_state()
        # 1000.0 - 984.0 = 16.0 > 15.0 -> expired
        state.set_safety_intent({
            "kind": "flee",
            "why": "old hostile",
            "severity": "soft",
            "at": 984.0,
        })

        with patch("mcagent.loop.policy.time.monotonic", return_value=1000.0):
            dec = RulePlanner(registry=reg, min_verified="offline").choose(state)
        self.assertIsNone(state.safety_intent)
        self.assertIsNotNone(dec.skill)
        self.assertEqual(dec.skill.name, "gather_wood")
        self.assertFalse(dec.safety_escape)

        # Fresh intent (1000.0 - 990.0 = 10.0 <= 15.0) -> still active and dispatches escape
        state.set_safety_intent({
            "kind": "flee",
            "why": "fresh hostile",
            "severity": "soft",
            "at": 990.0,
        })
        with patch("mcagent.loop.policy.time.monotonic", return_value=1000.0):
            dec_fresh = CampaignPlanner(mode="campaign", strategy="rule", min_verified="offline", registry=reg).select(state, [])
        self.assertIsNotNone(state.safety_intent)
        self.assertIsNotNone(dec_fresh.skill)
        self.assertEqual(dec_fresh.skill.name, "emergency_escape")
        self.assertEqual(dec_fresh.skill.args["intent"], "flee")
        self.assertTrue(dec_fresh.safety_escape)


if __name__ == "__main__":
    unittest.main()
