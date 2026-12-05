"""Offline policy and loop scenarios for mob-clearing reconnects and run handoffs."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.client import ApiError, Client
from mcagent.loop import brake_ledger
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.flee_retry import flee_oscillation_active, flee_retry_scope, flee_stall_active, record_flee_result
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.runtime import Replan
from mcagent.skills import surface_return
from mcagent.skills.base import _COOLDOWN, Param, Skill, rec
from mcagent.skills.combat_eval import evaluate_evasion_feasibility, should_relog_clear_hostiles
from mcagent.skills.escape import _flee_hostile
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.tunnel_seal import tunnel_hostile_isolated
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_surface_return import park_return

ORIGIN = (-8.5, 64.0, -8.5)
HANDOFF_VERSION = "candidate-2"


def open_ground(world):
    x, y, z = map(math.floor, ORIGIN)
    world.blocks.update({(x + dx, y - 1, z + dz): "stone"
                         for dx in range(-1, 2) for dz in range(-1, 2)})


def mob(name, eid, dx, dz=0, *, dy=0):
    x, y, z = ORIGIN
    return {"type": "hostile", "name": name, "id": eid, "pos": [x + dx, y + dy, z + dz],
            "dist": math.hypot(dx, dy, dz), "health": 20}


class RelogWorld(GridWorld):
    def __init__(self):
        super().__init__(pos=ORIGIN, items={"oak_log": 1})
        self.st.update(dimension="overworld", is_day=True)
        self.now = 100.0
        self.disconnect_delay_s = 0.0
        self.disconnect_status_not_ready = False
        self._disconnect_at = None
        self._last_disconnect_mono = None
        self.log = lambda *_: None
        self.stop_released = True
        self.mobs = []
        self.after_relog = []
        self.hurt_by = None
        self.moves_on_ready = None
        self.escape_error = ""
        self.escape_damage = 0.0

    def set_mobs(self, mobs):
        self.mobs = mobs
        self.st["nearest_hostile"] = min(mobs, key=lambda m: m["dist"], default=None)

    def get_entities(self, radius=32, types=None):
        self.calls.append(("get_entities", {"radius": radius}))
        observed = [{**m, "dist": math.dist(self.st["pos"], m["pos"])} for m in self.mobs]
        return {"entities": [m for m in observed if m["dist"] <= radius]}

    def events(self, since=0, limit=100):
        if self.hurt_by and since == 0:
            return {"last_seq": 1, "events": [{"seq": 1, "type": "hurt", **self.hurt_by}]}
        return super().events(since, limit)

    def advancements(self, **kwargs):
        return {"advancements": []}

    def stop(self):
        return {**super().stop(), "released": self.stop_released}

    def sleep(self, seconds):
        self.now += seconds

    def status(self, timeout=10):
        if self._disconnect_at is not None and self.now >= self._disconnect_at:
            if self.disconnect_status_not_ready:
                return {"ready": False}
            raise ApiError("not_connected", "disconnect completed")
        return super().status(timeout=timeout)

    def disconnect(self):
        self.calls.append(("disconnect", {}))
        self._last_disconnect_mono = self.now
        self._disconnect_at = self.now + self.disconnect_delay_s

    def ensure_connected(self, *, min_interval_s):
        self.calls.append(("ensure_connected", {"min_interval_s": min_interval_s}))
        with patch("mcagent.client.time") as clock:
            clock.monotonic.side_effect = lambda: self.now
            clock.sleep.side_effect = self.sleep
            return Client.ensure_connected(self, min_interval_s=min_interval_s)

    def connect(self, timeout=20):
        self.calls.append(("connect", {}))
        self._disconnect_at = None
        self.set_mobs(self.after_relog)
        if self.moves_on_ready is not None:
            self.st["pos"] = self.moves_on_ready
        return {"ok": True}

    def wait_ready(self, timeout=120):
        self.calls.append(("wait_ready", {}))
        return self.status()


class RelogTriggerTests(unittest.TestCase):
    def setUp(self):
        self.world = RelogWorld()
        self.ex, self.state = self.world.session()

    def decide(self, mobs, goal=None, **kwargs):
        self.world.set_mobs(mobs)
        self.state.set_status(self.world.status())
        return should_relog_clear_hostiles(self.ex, self.state, goal, **kwargs)

    def test_surrounded_and_same_quadrant_pack_are_distinct_reasons(self):
        one = mob("zombie", 1, 9, 8)
        for expected, pack in (
            ("surrounded", [one, mob("skeleton", 2, -9, 3), mob("zombie", 3, -3, -9)]),
            ("hostile_count", [one, mob("skeleton", 2, 10, 3), mob("zombie", 3, 6, 9)]),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(self.decide(pack).reason, expected)
        self.assertIsNone(self.decide([one, mob("skeleton", 2, 11, 3), mob("zombie", 3, 15, 5)]))

    def test_neutral_species_do_not_turn_two_enemies_into_a_pack(self):
        hostiles = [mob("zombie", 1, 11, 5), mob("skeleton", 2, -10, 6)]
        # likely_attacker is nearest, not a confirmed source (v1.3.21 §3.6).
        stander = mob("enderman", 3, -9, -8)
        self.state.drain(self.world)
        self.world.hurt_by = {"source": "mob_attack", "source_entity": hostiles[0], "likely_attacker": stander}
        self.state.drain(self.world)
        for neutral in (stander, mob("spider", 3, -9, -8), mob("zombified_piglin", 3, -9, -8)):
            with self.subTest(neutral=neutral["name"]):
                self.assertIsNone(self.decide([neutral]))
                self.assertIsNone(self.decide([*hostiles, neutral]))

    def test_confirmed_neutral_attacker_and_night_spider_count(self):
        hostiles = [mob("zombie", 1, 11, 5), mob("skeleton", 2, -10, 6)]
        spider = mob("spider", 3, -9, -8)
        self.world.st["is_day"] = False
        self.assertEqual(self.decide([*hostiles, spider]).reason, "surrounded")
        self.world.st["is_day"] = True
        self.state.drain(self.world)
        enderman = mob("enderman", 3, -9, -8)
        self.world.hurt_by = {"source": "mob_attack", "source_entity": enderman}
        self.state.drain(self.world)
        self.assertEqual(self.decide([*hostiles, enderman]).reason, "surrounded")

    def test_high_risk_threshold_and_target_exemption(self):
        # A dry exit exists; only immediate/high-risk mobs bypass the evasion check.
        self.world.blocks[-8, 63, -9] = "stone"
        self.assertEqual(self.decide([mob("creeper", 1, 7)]).threat, "creeper")
        self.assertIsNone(self.decide([mob("creeper", 1, 7.1)]))
        for name in ("witch", "ravager", "piglin_brute", "ghast", "warden", "blaze"):
            with self.subTest(name=name):
                self.assertEqual(self.decide([mob(name, 1, 12)]).threat, name)
        blaze = mob("blaze", 1, 4)
        self.assertIsNone(self.decide([blaze], "obtain_blaze_rod"))
        self.assertIsNone(self.decide([mob("ghast", 1, 5)], "spyglass_at_ghast"))
        self.assertIsNotNone(self.decide([blaze, mob("blaze", 2, 5), mob("blaze", 3, 6)], "obtain_blaze_rod"))

    def test_circling_phantom_does_not_trigger_or_count_toward_a_pack(self):
        circling = mob("phantom", 1, math.sqrt(105), dy=8)  # dist=13
        distant_mobs = [mob("zombie", 2, -11, 5), mob("skeleton", 3, 10, -6)]
        self.assertIsNone(self.decide([circling]))
        self.assertIsNone(self.decide([circling, *distant_mobs]))

    def test_phantom_requires_both_dive_thresholds_even_after_escape_failure(self):
        self.world.st["health"] = 8
        for dx, dy in ((3, 4), (7, 1.5)):
            with self.subTest(dx=dx, dy=dy):
                self.assertIsNone(self.decide([mob("phantom", 1, dx, dy=dy)], escape_failed=True))
        self.world.st["health"] = 20
        for dx, dz, dy in ((3, 3, 1.5), (6, 0, 0), (3, 0, 3)):
            with self.subTest(dx=dx, dz=dz, dy=dy):
                trigger = self.decide([mob("phantom", 1, dx, dz, dy=dy)])
                self.assertEqual((trigger.reason, trigger.threat), ("unwinnable_hostile", "phantom"))

    def test_recent_hurt_exempts_only_the_confirmed_phantom_attacker(self):
        attacker = mob("phantom", 1, math.sqrt(105), dy=8)
        other = mob("phantom", 2, 8, dy=8)
        self.state.drain(self.world)
        self.world.hurt_by = {"source": "mob_attack", "source_entity": attacker, "likely_attacker": other}
        self.state.drain(self.world)
        self.assertIsNone(self.decide([other]))
        trigger = self.decide([other, attacker])
        self.assertEqual((trigger.reason, trigger.threat), ("unwinnable_hostile", "phantom"))
        self.assertEqual([m["id"] for m in trigger.hostiles], [attacker["id"]])

    def test_ordinary_mob_requires_closeness_weakness_and_blocked_escape(self):
        self.world.st["health"] = 12
        for name in ("zombie", "skeleton", "drowned"):
            with self.subTest(name=name):
                self.assertIsNone(self.decide([mob(name, 1, 12)]))
                self.assertIsNone(self.decide([mob(name, 1, 8.01)]))
        zombie = mob("zombie", 1, -8)
        self.assertEqual(self.decide([zombie]).threat, "zombie")
        self.assertIsNone(self.decide([zombie], "kill_a_mob"))
        self.world.blocks[-8, 63, -9] = "stone"
        self.world.invalidate_block_cache()
        self.assertIsNone(self.decide([zombie]))
        self.world.blocks.clear()
        self.world.invalidate_block_cache()
        self.state.set_inventory({"items": [{"name": "diamond_sword", "count": 1}]})
        self.assertIsNone(self.decide([zombie]))

    def test_blocked_escape_triggers_at_new_single_mob_power_threshold(self):
        self.world.st["health"] = 11  # 11 * 5 / (20 * 3.2) ≈ 0.86
        self.state.set_inventory({"items": [{"name": "stone_sword", "count": 1}]})
        self.assertEqual(self.decide([mob("zombie", 1, 8)]).reason, "unwinnable_hostile")

    def test_low_hp_close_threats_override_open_terrain(self):
        open_ground(self.world)
        self.world.st["health"] = 10
        zombie, skeleton = mob("zombie", 1, 6), mob("skeleton", 2, 10)
        self.assertTrue(evaluate_evasion_feasibility(self.ex, self.state, [zombie]).can_evade)
        for enemy in (zombie, skeleton):
            with self.subTest(enemy=enemy["name"]):
                trigger = self.decide([enemy])
                self.assertEqual((trigger.reason, trigger.threat), ("low_hp_hostile", enemy["name"]))
        self.assertIsNone(self.decide([mob("zombie", 1, 6.01)]))
        self.assertIsNone(self.decide([mob("skeleton", 2, 10.01)]))
        self.state.set_inventory({"items": [{"name": "diamond_sword", "count": 1}]})
        self.assertIsNone(self.decide([zombie]))  # Advantage, no recent hurt.
        self.state.drain(self.world)
        self.world.hurt_by = {"source": "mob_attack", "source_entity": zombie}
        self.state.drain(self.world)
        self.assertEqual(self.decide([zombie]).reason, "low_hp_hostile")

    def test_two_close_non_target_enemies_override_open_terrain_only_if_outmatched(self):
        open_ground(self.world)
        pack = [mob("zombie", 1, -8), mob("husk", 2, 8)]
        self.assertEqual(self.decide(pack).reason, "hostile_count")
        self.assertIsNone(self.decide(pack, target_mob="husk"))
        self.assertIsNone(self.decide([pack[0], mob("husk", 2, 8.01)]))
        self.state.set_inventory({"items": [{"name": "netherite_sword", "count": 1},
                                            {"name": "shield", "count": 1}]})
        self.world.st["armor"] = {"torso": {"name": "diamond_chestplate"}}
        self.assertIsNone(self.decide(pack))

    def test_escape_failure_range_and_target_or_daylight_exemptions(self):
        open_ground(self.world)
        for enemy, goal in ((mob("zombie", 1, 3), "kill_a_mob"),
                            (mob("skeleton", 2, 3), "deflect_arrow")):
            with self.subTest(goal=goal):
                self.world.st["health"] = 10
                self.assertIsNone(self.decide([enemy], goal, escape_failed=True))
                self.assertIsNone(self.decide([enemy], goal))
                self.assertIsNone(self.decide([enemy], target_mob=enemy["name"], escape_failed=True))
        self.world.st["health"] = 20
        self.assertIsNone(self.decide([mob("zombie", 1, 10)], escape_failed=True))
        self.world.st["is_day"] = False
        self.assertEqual(self.decide([mob("zombie", 1, 10)], escape_failed=True).reason, "escape_failed")
        self.assertIsNone(self.decide([mob("zombie", 1, 10.01)], escape_failed=True))

    def test_empty_pack_keeps_ordinary_hostiles_in_world_even_after_failed_escape(self):
        self.world.items.clear()
        self.state.set_inventory(self.world.inventory())
        self.world.st.update(health=8, is_day=False)
        for name in ("zombie", "husk"):
            with self.subTest(name=name):
                enemy = mob(name, 1, 3)
                self.assertIsNone(self.decide([enemy]))
                self.assertIsNone(self.decide([enemy], escape_failed=True))
        self.assertIsNone(self.decide([mob("zombie", 1, 3), mob("husk", 2, -3), mob("skeleton", 3, 0, -4)]))
        self.assertIsNone(self.decide([mob("zombie", 1, 3), mob("creeper", 2, 7.01)]))
        self.assertEqual(self.decide([mob("creeper", 2, 7)]).threat, "creeper")

    def test_only_useful_stock_restores_ordinary_relog(self):
        self.world.st.update(health=8, is_day=False)
        enemy = mob("husk", 1, 3)
        self.state.set_inventory({"items": [{"name": "dirt", "count": 8}]})
        self.assertIsNone(self.decide([enemy]))
        for item in ("wooden_pickaxe", "minecraft:oak_log", "raw_iron", "cod"):
            with self.subTest(item=item):
                self.world.items = {item: 1}
                self.state.invalidate_inventory()
                self.assertEqual(self.decide([enemy]).reason, "low_hp_hostile")

    def test_sealed_shelter_never_scans_or_relogs(self):
        self.state.set_sealed_shelter({"dim": "overworld", "pos": ORIGIN})
        self.assertIsNone(self.decide([mob("creeper", 1, 3), mob("zombie", 2, 4), mob("zombie", 3, 5)],
                                      escape_failed=True))
        self.assertFalse(self.world.calls)


class DigUntilInterrupted(Skill):
    name = "dig_until_interrupted"
    goal = "relog_test:dig"

    def run(self, ex, state):
        try:
            ex.posture(sneak=True)
            yield rec("dig", ex.dig([0, 63, 0]))
            ex.client.set_mobs([mob("witch", 1, 6)])
            state.refresh_status(ex.client, max_age_s=0)
            yield rec("dig", ex.dig([0, 63, 1]))
            yield rec("dig", ex.dig([0, 63, 2]))
        finally:
            ex.posture(sneak=False)


class TestEscapeSkill(Skill):
    name = "emergency_escape"
    goal = "relog_test:flee"
    params = {"intent": Param(str, "intent", default="flee", choices=("flee",))}

    @classmethod
    def blocked(cls, state):
        return "no close threat" if (state.st.get("nearest_hostile") or {}).get("dist", math.inf) > 12 else ""

    def run(self, ex, state):
        if ex.client.escape_error:
            raise Replan(ex.client.escape_error)
        if ex.client.escape_damage:
            result = ex.move_to(pos=state.pos)
            ex.client.st.update(health=state.hp - ex.client.escape_damage, on_ground=False)
            ex.client.st["pos"][1] += 0.5
            yield rec("move_to", result)
        yield rec("move_to", ex.move_to(pos=[ORIGIN[0] - 25, ORIGIN[1], ORIGIN[2]]))


class StalledFlee(Skill):
    name = "emergency_escape"
    goal = "safety:{intent}"
    params = TestEscapeSkill.params
    cooldown_s = 1.0

    def run(self, ex, state):
        ex.client.now += 1.0  # Exercise the terrain retry budget, not instantaneous failure.
        yield rec("move_to", ex.move_to(pos=state.pos))
        raise Replan(ex.client.escape_error)


class EscapeScout(Skill):
    name = "scout_island"
    goal = "explore:island"
    params = {"radius": Param(int, "radius", default=24)}

    def run(self, ex, state):
        yield rec("move_to", ex.move_to(pos=[state.pos[0] - 2, *state.pos[1:]]))


class CoveredSkeletonWorld(RelogWorld):
    def __init__(self):
        super().__init__()
        self.st["pos"] = [0.5, 25.0, 0.5]
        self.mobs = [{"id": 7, "type": "hostile", "name": "skeleton", "pos": [9.5, 25.0, 0.5]}]
        self.blocks.update({(x, 24, z): "stone" for x in range(-20, 11) for z in range(-6, 7)})
        self.cover = [(3, y, z) for y in (25, 26) for z in range(3)]
        self.blocks.update(dict.fromkeys(self.cover, "stone"))

    def status(self, timeout=10):
        st = super().status(timeout=timeout)
        mobs = [{**m, "dist": math.dist(st["pos"], m["pos"])} for m in self.mobs]
        st["nearest_hostile"] = min(mobs, key=lambda m: m["dist"], default=None)
        return st

    def control(self, **keys):
        self.calls.append(("control", keys))
        pos = self.st["pos"]
        pos[2] = 2.0 if pos[2] == 0.5 else 0.5
        return {"pos": list(pos), "moved": 1.5}


class EscapeVerificationTests(unittest.TestCase):
    def setUp(self):
        self.world = CoveredSkeletonWorld()
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(mode="focus", focus_skill=DigUntilInterrupted.name, registry={
            DigUntilInterrupted.name: DigUntilInterrupted, EmergencyEscape.name: EmergencyEscape,
        })
        self.planner.rules.station_client = self.world

    def test_same_covered_skeleton_gives_way_to_work_instead_of_another_sidestep(self):
        first = drive(EmergencyEscape(intent="flee"), self.ex, self.state)
        self.assertTrue(any(step.get("skeleton_cover") for step in first))
        self.assertAlmostEqual(math.dist(self.state.pos, (0.5, 25.0, 0.5)), 1.5)
        self.state.set_safety_intent({"kind": "flee", "severity": "soft"})
        with self.assertRaisesRegex(Replan, "掩体.*退避"):
            drive(EmergencyEscape(intent="flee"), self.ex, self.state)

        for _ in range(3):
            decision = self.planner.select(self.state, [])
            self.assertEqual(decision.skill.name, DigUntilInterrupted.name)
        self.assertEqual(self.ex.acts, ["control"])

        # Removing the wall while keeping the same stance and enemy must release the hold.
        for cell in self.world.cover:
            del self.world.blocks[cell]
        self.assertEqual(self.planner.select(self.state, []).skill.name, EmergencyEscape.name)

    def test_armored_flee_gives_way_after_one_sidestep_behind_cover_within_eight_blocks(self):
        self.world.st["armor_points"] = 5
        self.world.mobs[0]["pos"][0] = 7.3  # 6.8 m before the sidestep, still under 8 m afterward.
        self.state.set_status(self.world.status())
        self.state.set_safety_intent({"kind": "flee", "severity": "soft"})

        drive(EmergencyEscape(intent="flee"), self.ex, self.state)
        with self.assertRaisesRegex(Replan, "掩体.*退避"):
            drive(EmergencyEscape(intent="flee"), self.ex, self.state)

        self.assertEqual(self.ex.acts, ["control"])
        self.assertEqual(self.planner.select(self.state, []).skill.name, DigUntilInterrupted.name)

    def test_second_shooter_cancels_hold_even_if_nearest_hostile_has_not_changed(self):
        drive(EmergencyEscape(intent="flee"), self.ex, self.state)
        with self.assertRaisesRegex(Replan, "掩体.*退避"):
            drive(EmergencyEscape(intent="flee"), self.ex, self.state)
        self.state.set_safety_intent({"kind": "flee", "severity": "soft"})
        self.world.mobs.append({"id": 8, "type": "hostile", "name": "pillager", "pos": [-9.0, 25.0, 2.0]})
        self.state.set_status(self.world.status())
        self.assertEqual(self.planner.select(self.state, []).skill.name, EmergencyEscape.name)

    def test_open_retreat_does_not_count_until_outside_effective_ranged_distance(self):
        def retreat(ex, state, intent):
            result = ex.move_to(pos=destination)
            state.refresh_status(ex.client, max_age_s=0)
            yield rec("move_to", result)
            return True

        self.world.blocks.clear()
        with patch("mcagent.skills.escape.escape_hazard_step", retreat):
            destination = [0.5, 25.0, 4.5]  # Moves four blocks but only clears 9.85 m.
            with self.assertRaisesRegex(Replan, "远程敌怪仍在有效逃生距离内"):
                drive(EmergencyEscape(intent="flee"), self.ex, self.state)
            destination = [0.5, 25.0, 5.0]  # A 0.5 m step crosses the actual 10 m threshold.
            drive(EmergencyEscape(intent="flee"), self.ex, self.state)

    def test_critical_melee_retreat_requires_the_expanded_clearance_after_a_sidestep(self):
        def retreat(ex, state, intent):
            result = ex.move_to(pos=destination)
            state.refresh_status(ex.client, max_age_s=0)
            yield rec("move_to", result)
            return True

        self.world.st["health"] = 2
        self.world.mobs = [{"id": 7, "type": "hostile", "name": "zombie", "pos": [9.0, 25.0, 0.5]}]
        self.state.set_status(self.world.status())
        with patch("mcagent.skills.escape.escape_hazard_step", retreat):
            destination = [0.5, 25.0, 2.0]  # Valid movement, but still 8.63 m from the zombie.
            with self.assertRaisesRegex(Replan, "脱离未完成"):
                drive(EmergencyEscape(intent="flee"), self.ex, self.state)
            destination = [-1.0, 25.0, 2.0]  # Now beyond the 9 m clearance.
            drive(EmergencyEscape(intent="flee"), self.ex, self.state)


class FleeRetryTests(unittest.TestCase):
    far_stall = "脱离未完成：远距撤退未产生 1.5m 水平位移，也未拉开 2m 敌距"

    def test_three_moving_far_or_ranged_failures_activate_regional_backoff(self):
        for reason in (self.far_stall, "脱离未完成：远程敌怪仍在有效逃生距离内"):
            with self.subTest(reason=reason):
                world = RelogWorld()
                world.set_mobs([mob("skeleton", 7, 8.5)])
                _, state = world.session()
                scope = flee_retry_scope(state)
                other = (ORIGIN[0], ORIGIN[1], ORIGIN[2] + 1)
                for attempt, (start, end) in enumerate(((ORIGIN, other), (other, ORIGIN), (ORIGIN, other)), 1):
                    world.st["pos"] = list(end)
                    state.set_status(world.status())
                    record_flee_result(state, scope, start, reason)
                    self.assertEqual(flee_oscillation_active(state), attempt == 3)

                world.set_mobs([mob("skeleton", 7, 3.5)])
                state.set_status(world.status())
                self.assertFalse(flee_oscillation_active(state))

    def test_mixed_close_and_no_route_failures_count_at_ranged_distance(self):
        world = RelogWorld()
        world.set_mobs([mob("skeleton", 7, 9.6)])
        _, state = world.session()
        scope = flee_retry_scope(state)
        close = "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"
        no_route = "脱离未完成：未找到可确认的安全退路"
        with patch("mcagent.loop.flee_retry.time") as clock:
            clock.monotonic.side_effect = lambda: world.now
            for reason in (close, no_route):
                record_flee_result(state, scope, ORIGIN, reason)
                self.assertFalse(flee_oscillation_active(state))
                world.now += 3.0
            record_flee_result(state, scope, ORIGIN, close)
            self.assertTrue(flee_oscillation_active(state))
            world.now += 14.75
            self.assertTrue(flee_oscillation_active(state))
            world.now += 0.25
            self.assertFalse(flee_oscillation_active(state))

    def test_two_same_cell_far_stalls_activate_cell_backoff(self):
        world = RelogWorld()
        world.set_mobs([mob("zombie", 7, 8.5)])
        _, state = world.session()
        scope = flee_retry_scope(state)
        record_flee_result(state, scope, ORIGIN, self.far_stall)
        self.assertFalse(flee_stall_active(state))
        record_flee_result(state, scope, ORIGIN, self.far_stall)
        self.assertTrue(flee_stall_active(state))
        self.assertFalse(flee_oscillation_active(state))


class TunnelSealRetryTests(unittest.TestCase):
    def _seal(self, world, threat):
        x, y, z = map(math.floor, ORIGIN)
        open_ground(world)
        world.items.update(cobblestone=2, stone_pickaxe=1)
        world.blocks.update({(x - 1, y + dy, z + dz): "stone" for dy in (0, 1) for dz in (-1, 1)})
        world.blocks[(x, y + 2, z)] = "stone"
        world.set_mobs([threat])
        ex, state = world.session()
        steps = drive(EmergencyEscape(intent="flee"), ex, state)
        self.assertEqual([s["pos"] for s in steps if s.get("tunnel_seal")],
                         [[x - 1, y, z], [x - 1, y + 1, z]])
        return ex, state

    def test_stepped_tunnel_and_distant_walled_mob_do_not_restart_flee(self):
        for dy, far_mob in ((1, None), (-1, None), (0, "zombie"), (0, "skeleton")):
            with self.subTest(dy=dy, far_mob=far_mob):
                world = RelogWorld()
                if far_mob:
                    world.st["health"] = 6.0  # Scan includes shooters out to 14 m.
                creeper = mob("creeper", 7, -7, dy=dy)
                ex, state = self._seal(world, creeper)
                if far_mob:
                    x, y, z = map(math.floor, ORIGIN)
                    world.blocks.update({(x + 3, y + h, z): "stone" for h in (0, 1)})
                    world.set_mobs([creeper, mob(far_mob, 8, 13)])
                state.set_status(world.status())
                self.assertTrue(tunnel_hostile_isolated(state, state.st, world))
                steps = drive(EmergencyEscape(intent="flee"), ex, state)
                self.assertEqual([s["op"] for s in steps], ["hold_tunnel_seal"])
                self.assertEqual(ex.acts, ["place", "place"])

    def test_second_near_mob_must_be_behind_the_seal_or_other_solid_cover(self):
        world = RelogWorld()
        creeper = mob("creeper", 7, -7)
        _, state = self._seal(world, creeper)
        world.set_mobs([creeper, mob("zombie", 8, -8, dy=1)])
        state.set_status(world.status())
        self.assertTrue(tunnel_hostile_isolated(state, state.st, world))

        world.set_mobs([creeper, mob("zombie", 8, 8)])
        state.set_status(world.status())
        self.assertFalse(tunnel_hostile_isolated(state, state.st, world))
        x, y, z = map(math.floor, ORIGIN)
        world.blocks.update({(x + 3, y + h, z): "stone" for h in (0, 1)})
        self.assertTrue(tunnel_hostile_isolated(state, state.st, world))

    def test_failed_retreat_cannot_breach_either_seal_block_before_expiry(self):
        class BlockedRetreatWorld(RelogWorld):
            def move_to(self, *args, **kwargs):
                self.calls.append(("blocked_move", {"pos": kwargs["pos"]}))
                raise ApiError("path_not_found", "石坑没有已开启的退路")

        for level in (0, 1):
            with self.subTest(level=level):
                world = BlockedRetreatWorld()
                ex, state = self._seal(world, mob("creeper", 7, -7))
                seal = state.tunnel_seal
                x, y, z = map(math.floor, ORIGIN)
                y += level
                cut = (x - 1, y, z)
                world.blocks.pop((x - 1, y + 1, z), None)
                for dx, dz in ((1, 0), (0, 1), (0, -1)):
                    for h in (0, 1):
                        world.blocks[(x + dx, y + h, z + dz)] = "bedrock"
                world.st["pos"][1] = y
                world.set_mobs([mob("creeper", 8, 7.5)])

                with patch("mcagent.skills.tunnel_seal.monotonic", return_value=seal.sealed_at + 29):
                    drive(_flee_hostile(ex, state), ex)
                self.assertEqual(world.blocks.get(cut), "cobblestone")
                self.assertNotIn("dig", ex.acts)
                self.assertNotIn("blocked_move", [name for name, _ in world.calls])

                with patch("mcagent.skills.tunnel_seal.monotonic", return_value=seal.sealed_at + 31):
                    drive(_flee_hostile(ex, state), ex)
                self.assertNotIn(cut, world.blocks)
                self.assertIn("blocked_move", [name for name, _ in world.calls])


class RelogLoopTests(unittest.TestCase):
    def setUp(self):
        self.world = RelogWorld()
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(mode="focus", focus_skill=DigUntilInterrupted.name, registry={
            DigUntilInterrupted.name: DigUntilInterrupted, TestEscapeSkill.name: TestEscapeSkill,
        })
        self.logs = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.logs.cleanup)
        self.observer = SoakObserver(self.logs.name)
        self.loop = MainLoop(self.world, self.state, self.ex, self.planner, observer=self.observer,
                             config=LoopConfig(enable_monitor=False, max_steps=3, enable_roadside_scan=False),
                             sleep=self.world.sleep, clock=lambda: self.world.now, log=lambda *_: None)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def dispatch_escape(self):
        open_ground(self.world)
        self.world.set_mobs([mob("zombie", 1, 3)])
        self.planner.focus_skill = TestEscapeSkill.name
        self.loop.config.idle_sleep_s = 0

    def test_escape_replan_relogs_before_next_dispatch(self):
        self.dispatch_escape()
        self.world.escape_error = "脱离未完成：敌对生物仍处于近战威胁距离"
        self.loop.run()
        end, = self.event_rows("skill_end")
        self.assertEqual(end["outcome"], "replan")
        self.assertEqual(end["error_msg"], self.world.escape_error)
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual((clear["reason"], clear["threat"], clear["remaining_hostiles"]),
                         ("escape_failed", "zombie", 0))

    def test_damage_mid_escape_relogs_on_knockback_before_another_action(self):
        self.dispatch_escape()
        self.world.escape_damage = 3.0  # Still above the low-HP trigger.
        self.loop.run()
        end, = self.event_rows("skill_end")
        self.assertEqual(end["outcome"], "safety_preempted")
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual(clear["reason"], "escape_failed")
        self.assertEqual([name for name, _ in self.world.calls].count("move_to"), 1)

    def test_escape_failure_expires_even_if_threat_remains(self):
        self.dispatch_escape()
        self.world.escape_error = "未找到可确认的安全退路"
        self.world.stop_released = False
        self.loop.config.max_seconds = 0.5
        with patch("time.monotonic", side_effect=lambda: self.world.now):
            self.loop.run()
        self.assertNotIn("disconnect", [name for name, _ in self.world.calls])
        self.world.stop_released = True
        self.world.now += 15.0
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())

    def test_empty_pack_reaches_emergency_escape_without_disconnecting(self):
        self.world.items.clear()
        self.state.invalidate_inventory()
        self.world.st.update(health=8, is_day=False)
        self.world.set_mobs([mob("husk", 1, 3)])
        self.loop.config.max_steps = 1
        self.loop.run()
        self.assertIn("move_to", [name for name, _ in self.world.calls])
        self.assertNotIn("disconnect", [name for name, _ in self.world.calls])
        self.assertFalse(self.event_rows("relog_mob_clear"))

    def run_stalled_flee(self, *, distance=13.5, scout=False, relog=True, error=None):
        self.world.st["health"] = 0.2
        self.world.set_mobs([mob("skeleton", 1, distance)])
        self.world.escape_error = error or "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"
        self.state.set_safety_intent({"kind": "flee", "severity": "soft"})
        self.planner.registry["emergency_escape"] = StalledFlee
        if scout:
            self.planner.registry["scout_island"] = EscapeScout
        self.loop.config.enable_mob_relog = relog
        # No ordinary cooldown: the next dispatch directly exercises the same-cell backoff.
        self.loop.config.failure_cooldown_cap_s = 0.0
        self.loop.config.idle_sleep_s = 0.0
        return self.loop.run()

    def test_two_instant_close_flee_failures_switch_to_scout(self):
        self.dispatch_escape()
        self.world.st["health"] = 1.0
        self.world.set_mobs([mob("zombie", 1, 4.7)])
        self.world.escape_error = "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"
        self.planner.registry["scout_island"] = EscapeScout
        self.loop.config.enable_mob_relog = False
        self.loop.config.max_steps = 1

        self.loop.config.max_seconds = 1.0
        with patch("time.monotonic", side_effect=lambda: self.world.now):
            result = self.loop.run()

        self.assertEqual(result.skills_replan, 2)
        self.assertEqual(result.stop_reason, "max_steps_reached")
        self.assertEqual([args["pos"] for name, args in self.world.calls if name == "move_to"],
                         [[ORIGIN[0] - 2, *ORIGIN[1:]]])

    def test_two_zero_progress_failures_switch_to_scout_with_relog_disabled(self):
        self.run_stalled_flee(scout=True, relog=False)
        moves = [args["pos"] for name, args in self.world.calls if name == "move_to"]
        self.assertEqual(moves, [list(ORIGIN), list(ORIGIN), [ORIGIN[0] - 2, *ORIGIN[1:]]])
        self.assertFalse(self.event_rows("relog_mob_clear"))

    def test_two_zero_progress_failures_hold_safety_when_scout_unavailable(self):
        result = self.run_stalled_flee(relog=False, error="脱离未完成：未找到可确认的安全退路")
        self.assertEqual(result.steps, 2)
        self.assertTrue(result.stop_reason.startswith("idle:"))
        self.assertNotIn("dig", [name for name, _ in self.world.calls])

        # Repositioning to a different foot block releases this cell's cooldown.
        self.world.st["pos"][0] -= 1
        self.state.set_status(self.world.status())
        decision = self.planner.select(self.state, [])
        self.assertEqual(decision.skill.name, "emergency_escape")

    def test_three_no_route_failures_with_horizontal_progress_hold_in_region(self):
        move_to = self.world.move_to
        destinations = iter((ORIGIN[0] + 0.4, ORIGIN[0]) * 2)
        self.loop.config.max_steps = 4

        def sidestep(*args, pos, **kwargs):
            return move_to(*args, pos=[next(destinations), *pos[1:]], **kwargs)

        with patch.object(self.world, "move_to", side_effect=sidestep):
            result = self.run_stalled_flee(relog=False, error="脱离未完成：未找到可确认的安全退路")
        self.assertEqual(result.steps, 3)
        self.assertTrue(result.stop_reason.startswith("idle:"))

    def test_three_moving_flee_failures_hold_on_mine_stairs_then_allow_relog(self):
        self.world.st["pos"][1] = 38.0
        self.state.set_status(self.world.status())
        surface_return.remember_underground(self.state)
        self.state.set_safety_intent({"kind": "flee", "severity": "soft"})
        self.planner.registry["emergency_escape"] = StalledFlee
        self.loop.config.enable_mob_relog = False
        self.loop.config.failure_cooldown_cap_s = 0.0
        self.loop.config.idle_sleep_s = 0.0
        self.loop.config.max_steps = 5
        self.world.escape_error = "脱离未完成：敌对生物仍处于近战威胁距离"
        move_to = self.world.move_to
        low = (ORIGIN[0], 38.0, ORIGIN[2])
        high = (ORIGIN[0] + 1, 39.0, ORIGIN[2])
        creeper = {"type": "hostile", "name": "creeper", "id": 7,
                   "pos": [low[0], low[1], low[2] + 8.2], "dist": 8.2}
        self.world.set_mobs([creeper])

        def move_on_stairs(*args, pos, **kwargs):
            dest = high if tuple(pos) == low else low
            result = move_to(*args, pos=list(dest), **kwargs)
            self.world.set_mobs([{**creeper, "dist": math.dist(dest, creeper["pos"])}])
            self.world.now += 3.0
            return result

        with patch.object(self.world, "move_to", side_effect=move_on_stairs):
            result = self.loop.run()
        moves = [tuple(args["pos"]) for name, args in self.world.calls if name == "move_to"]
        self.assertEqual(moves, [high, low, high])
        self.assertEqual(result.steps, 3)
        self.assertTrue(result.stop_reason.startswith("idle:"))

        # No ordinary escape-failure relog was armed while relog was disabled.
        self.loop.config.enable_mob_relog = True
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual((clear["reason"], clear["threat"], clear["remaining_hostiles"]),
                         ("escape_failed", "creeper", 0))

    def test_covered_creeper_flee_does_not_repeat_a_timed_out_long_move(self):
        self.world.st["pos"][1] = 38.0
        x, y, z = map(math.floor, self.world.st["pos"])
        self.world.blocks.update({(x + dx, y - 1, z + dz): "stone"
                                  for dx in range(-5, 6) for dz in range(-5, 6)})
        self.world.blocks[x, y + 2, z] = "stone"
        self.world.set_mobs([{**mob("creeper", 7, 8), "pos": [x + 8.5, y, z + 0.5]}])
        self.state.set_status(self.world.status())

        def time_out(*args, pos, timeout, **kwargs):
            self.world.calls.append(("move_to", {"pos": pos, "timeout": timeout}))
            raise ApiError("timeout", "矿道长程寻路超时")

        with patch.object(self.world, "move_to", side_effect=time_out):
            for _ in range(2):
                with self.assertRaisesRegex(Replan, "脱离未完成：敌对生物仍处于近战威胁距离"):
                    drive(EmergencyEscape(intent="flee"), self.ex, self.state)
            moves = [args for name, args in self.world.calls if name == "move_to"]
            self.assertEqual([args["timeout"] for args in moves], [2.2])

            # A different world session must be allowed to probe its own route.
            self.world.st["server"] = "other"
            with self.assertRaisesRegex(Replan, "脱离未完成"):
                drive(EmergencyEscape(intent="flee"), self.ex, self.state)
            self.assertEqual(self.ex.acts.count("move_to"), 2)

    def test_ranged_threat_beyond_relog_radius_does_not_trigger_disconnect(self):
        result = self.run_stalled_flee(distance=14.5, scout=True)
        self.assertEqual(result.steps, 3)
        self.assertNotIn("disconnect", [name for name, _ in self.world.calls])

    def test_two_zero_progress_failures_relog_for_critical_hp_ranged_threat(self):
        self.run_stalled_flee()
        actions = [name for name, _ in self.world.calls]
        self.assertEqual(actions[:actions.index("disconnect")].count("move_to"), 2)
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual((clear["threat"], clear["remaining_hostiles"]), ("skeleton", 0))

    def test_relog_needs_nearby_footing_when_airborne_and_no_physical_hazard(self):
        open_ground(self.world)
        self.world.st.update(on_ground=False, pos=[ORIGIN[0], ORIGIN[1] + 3, ORIGIN[2]])
        self.threat()
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.world.st["pos"][1] = ORIGIN[1] + 1.5
        for flag in ("in_lava", "submerged", "on_fire"):
            with self.subTest(flag=flag):
                self.world.st[flag] = True
                self.threat()
                self.assertFalse(self.loop._maybe_relog_clear_hostiles())
                self.world.st[flag] = False
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def test_low_hp_nether_fire_allows_relog_only_without_contact_hazard(self):
        open_ground(self.world)
        self.world.st.update(dimension="the_nether", health=8.0, on_fire=True)
        for flag in ("in_lava", "submerged"):
            with self.subTest(flag=flag):
                self.world.st[flag] = True
                self.threat()
                self.assertFalse(self.loop._maybe_relog_clear_hostiles())
                self.world.st[flag] = False
        self.state.set_status(self.world.status())
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertIn("disconnect", [name for name, _ in self.world.calls])

    def event_rows(self, event):
        rows = (json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines())
        return [row for row in rows if row["event"] == event]

    def threat(self, distance=6):
        target = mob("creeper", 1, distance)
        target["pos"] = [self.world.st["pos"][0] + distance, *self.world.st["pos"][1:]]
        self.world.set_mobs([target])
        self.state.set_status(self.world.status())

    def test_order_and_cooldown_include_the_31_second_reconnect(self):
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual(self.world.calls, [
            ("get_entities", {"radius": 14}), ("stop", {}), ("disconnect", {}),
            ("ensure_connected", {"min_interval_s": 31.0}), ("connect", {}), ("wait_ready", {}),
            ("get_entities", {"radius": 14}),
        ])
        self.assertEqual(self.event_rows("relog_mob_clear")[0]["remaining_hostiles"], 0)
        self.threat()
        self.world.now += 3.99
        before = len(self.world.calls)
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual(len(self.world.calls), before)
        self.world.now = 135.0
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def _handoff_time(self):
        return 1_800_000_000 + self.world.now

    def _enable_handoff(self):
        run_dir = Path(self.logs.name)
        self.handoff_request = run_dir / "handoff.request"
        self.handoff_ready = run_dir / "handoff.ready"
        self.checkpoint = run_dir / "world-memo.json"
        self.loop.config.match_run_dir = run_dir
        self.loop.config.checkpoint_path = str(self.checkpoint)
        self.enterContext(patch("mcagent.loop.engine.time.time", side_effect=self._handoff_time))

    def _request_handoff(self):
        self.handoff_request.write_text(json.dumps({
            "version": HANDOFF_VERSION, "requested_at": self._handoff_time(),
        }), encoding="utf-8")

    def _assert_handoff_checkpoint(self):
        restored = WorldResourceMemo()
        self.assertTrue(restored.load_checkpoint(self.checkpoint))
        self.assertEqual(restored.spawn_pos, list(map(math.floor, ORIGIN)))

    def _assert_clean_handoff(self, result, reason):
        self.assertEqual(result.stop_reason, "handoff")
        ready = json.loads(self.handoff_ready.read_text(encoding="utf-8"))
        self.assertEqual((ready["version"], ready["reason"]), (HANDOFF_VERSION, reason))
        calls = [name for name, _ in self.world.calls]
        self.assertEqual(calls.count("disconnect"), 1)
        self.assertFalse({"connect", "ensure_connected"} & set(calls))
        self.assertNotIn("wait_ready", calls[calls.index("disconnect") + 1:])
        with self.assertRaises(ApiError) as disconnected:
            self.world.status()
        self.assertEqual(disconnected.exception.code, "not_connected")
        self._assert_handoff_checkpoint()
        return ready

    def test_handoff_replaces_relog_only_after_checkpoint_and_confirmed_disconnect(self):
        open_ground(self.world)
        self.threat(distance=3)
        self.world.disconnect_delay_s = 0.3
        self._enable_handoff()
        self._request_handoff()
        disconnect = self.world.disconnect
        status = self.world.status
        acknowledged_at, stale_ready_at, confirmed_at = [], [], []

        def disconnect_after_checkpoint():
            self._assert_handoff_checkpoint()
            self.assertFalse(self.handoff_ready.exists())
            acknowledged_at.append(self._handoff_time())
            disconnect()

        def observe_disconnect(timeout=10):
            try:
                frame = status(timeout=timeout)
            except ApiError as e:
                if e.code == "not_connected" and not confirmed_at:
                    self.assertFalse(self.handoff_ready.exists())
                    confirmed_at.append(self._handoff_time())
                raise
            if acknowledged_at and frame["ready"]:
                stale_ready_at.append(self._handoff_time())
                self.assertFalse(self.handoff_ready.exists())
            return frame

        with patch.object(self.world, "disconnect", side_effect=disconnect_after_checkpoint), \
                patch.object(self.world, "status", side_effect=observe_disconnect):
            result = self.loop.run()

        ready = self._assert_clean_handoff(result, "relog")
        self.assertTrue(stale_ready_at)
        self.assertTrue(confirmed_at)
        self.assertGreaterEqual(confirmed_at[0], acknowledged_at[0] + self.world.disconnect_delay_s)
        self.assertAlmostEqual(ready["disconnected_at"], confirmed_at[0])
        self.assertEqual(result.steps, 0)

    def test_handoff_catches_request_published_while_relog_is_disconnecting(self):
        open_ground(self.world)
        self.threat(distance=3)
        self.world.disconnect_delay_s = 0.3
        self._enable_handoff()
        disconnect = self.world.disconnect

        def publish_during_disconnect():
            disconnect()
            self._request_handoff()

        with patch.object(self.world, "disconnect", side_effect=publish_during_disconnect):
            result = self.loop.run()

        ready = self._assert_clean_handoff(result, "relog")
        heartbeat = json.loads((Path(self.logs.name) / "heartbeat.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(heartbeat["online_at"], 1_800_000_100)
        self.assertGreaterEqual(ready["disconnected_at"] - heartbeat["online_at"], 0.3)

    def _run_handoff_requested_during_dig(self, *, unsafe):
        self._enable_handoff()
        open_ground(self.world)

        def run_dig(_skill, ex, state):
            first = ex.dig([0, 63, 0])
            self._request_handoff()
            if unsafe:
                self.world.st.update(in_water=True)
                state.set_status(self.world.status())
                self.world.now += 3600.0  # Let the request expire while the skill is active.
            yield rec("dig", first)
            yield rec("dig", ex.dig([0, 63, 1]))

        with patch.object(DigUntilInterrupted, "run", run_dig):
            result = self.loop.run()

        end, = self.event_rows("skill_end")
        self.assertEqual((end["skill"], end["outcome"]), (DigUntilInterrupted.name, "completed"))
        self.assertEqual(result.skills_completed, 1)
        calls = self.world.calls
        self.assertIn(("disconnect", {}), calls)
        before_disconnect = calls[:calls.index(("disconnect", {}))]
        self.assertEqual([args["pos"] for name, args in before_disconnect if name == "dig"],
                         [[0, 63, 0], [0, 63, 1]])
        return result

    def test_handoff_waits_for_dry_landed_skill_to_finish(self):
        result = self._run_handoff_requested_during_dig(unsafe=False)
        self._assert_clean_handoff(result, "safe")

    def test_handoff_safe_in_sealed_shelter_with_nearby_hostile(self):
        open_ground(self.world)
        x, y, z = map(math.floor, ORIGIN)
        self.world.blocks[x, y + 2, z] = "stone"
        self.world.blocks[x + 1, y, z] = self.world.blocks[x + 1, y + 1, z] = "stone"
        self.state.set_sealed_shelter({"dim": "overworld", "pos": ORIGIN, "cap": (x, y + 2, z)})
        self.threat(distance=3)
        self.assertTrue(self.state.is_in_sealed_shelter())
        self._enable_handoff()
        self._request_handoff()

        result = self.loop.run()

        self._assert_clean_handoff(result, "safe")
        self.assertEqual(result.steps, 0)

    def test_handoff_timeout_lets_unsafe_skill_finish_before_disconnect(self):
        result = self._run_handoff_requested_during_dig(unsafe=True)
        self._assert_clean_handoff(result, "timeout")
        self.assertTrue(self.world.st["in_water"])

    def test_handoff_cannot_disconnect_if_written_checkpoint_is_invalid(self):
        open_ground(self.world)
        self._enable_handoff()
        self._request_handoff()

        def write_invalid_checkpoint(_memo, path, **_kwargs):
            Path(path).write_text("{", encoding="utf-8")

        with patch.object(WorldResourceMemo, "save_checkpoint", write_invalid_checkpoint), \
                patch.object(self.planner, "select",
                             return_value=PlanDecision(None, "idle", "test done", stop_episode=True)):
            result = self.loop.run()

        self.assertFalse(WorldResourceMemo().load_checkpoint(self.checkpoint))
        self.assertNotEqual(result.stop_reason, "handoff")
        self.assertFalse(self.handoff_ready.exists())
        self.assertNotIn("disconnect", [name for name, _ in self.world.calls])
        self.assertTrue(self.world.status()["ready"])

    def test_relog_waits_out_stale_ready_reads_then_reconnects(self):
        self.world.disconnect_delay_s = 0.3  # First two polls (0, 0.2s) see the old session.
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual(clear["remaining_hostiles"], 0)
        self.assertAlmostEqual(self.world.now, 131.4)  # 31s from observed disconnect.

    def test_relog_accepts_an_explicit_not_ready_status(self):
        self.world.disconnect_delay_s = 0.1
        self.world.disconnect_status_not_ready = True
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual(clear["remaining_hostiles"], 0)
        self.assertAlmostEqual(self.world.now, 131.2)

    def test_unconfirmed_disconnect_backs_off_without_reusing_old_session(self):
        self.world.disconnect_delay_s = 3.5
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        clear, = self.event_rows("relog_mob_clear")
        self.assertEqual(clear["error_code"], "timeout")
        self.assertIsNone(clear["remaining_hostiles"])
        self.assertEqual(self.world.now, 104.0)
        self.assertFalse({"ensure_connected", "connect", "wait_ready"} & {name for name, _ in self.world.calls})

    def test_teleport_to_spawn_backs_off_globally_for_600_seconds_after_ready(self):
        spawn = [17920, 102, 25600]
        memo_for(self.state).set_spawn(spawn)
        self.world.st["pos"] = [17980, 93, 25560]
        self.state.set_status(self.world.status())
        park_return(self, self.world, self.ex, self.state)
        self.world.moves_on_ready = spawn
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual(self.state.pos, spawn)
        self.assertTrue(self.loop._relog_teleports_to_spawn)
        self.assertTrue(self.event_rows("relog_mob_clear")[0]["teleported_to_spawn"])
        self.assertFalse(surface_return.return_pending(self.state))
        self.assertFalse(surface_return.is_underground(self.state))

        self.world.st["pos"] = [17940, 101, 25592]
        self.threat()
        for now in (220.0, 730.99):
            with self.subTest(now=now):
                self.world.now = now
                self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual([name for name, _ in self.world.calls].count("disconnect"), 1)
        self.world.now = 731.0  # Ready at 131.0, not the 100.0 disconnect.
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def relog_to_spawn_then_enter_mine(self):
        spawn = [ORIGIN[0] + 32, *ORIGIN[1:]]
        memo_for(self.state).set_spawn(spawn)
        self.world.moves_on_ready = spawn
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertTrue(self.loop._relog_teleports_to_spawn)
        self.world.moves_on_ready = None
        self.world.st["pos"] = [ORIGIN[0], 9.0, ORIGIN[2]]

    def test_in_place_relog_after_spawn_restores_normal_cooldown(self):
        self.relog_to_spawn_then_enter_mine()
        self.threat()
        self.world.now = 731.0  # 600s after the first reconnect became ready.
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertFalse(self.loop._relog_teleports_to_spawn)
        self.threat()
        self.world.now = 765.99
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.world.now = 766.0  # 35s from the second disconnect, not another 600s.
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertEqual([row["teleported_to_spawn"] for row in self.event_rows("relog_mob_clear")],
                         [True, False, False])

    def test_current_escape_failure_can_break_spawn_backoff_at_120_seconds(self):
        self.relog_to_spawn_then_enter_mine()
        self.threat(8.9)
        self.world.now = 236.0
        self.loop._mark_relog_escape_failure()
        self.world.now = 250.99  # Evidence is still fresh, but retry is too early.
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.world.now = 251.0  # 120s after ready, but the old failure has expired.
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.loop._mark_relog_escape_failure()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        _, clear = self.event_rows("relog_mob_clear")
        self.assertEqual((clear["reason"], clear["threat"], clear["remaining_hostiles"]),
                         ("escape_failed", "creeper", 0))

    def test_oscillating_escape_can_break_spawn_backoff_without_fresh_failure_marker(self):
        self.relog_to_spawn_then_enter_mine()
        self.threat(8.2)
        self.world.now = 251.0
        with patch("time.monotonic", side_effect=lambda: self.world.now):
            scope = flee_retry_scope(self.state)
            for _ in range(3):
                record_flee_result(self.state, scope, self.state.pos,
                                   "脱离未完成：敌对生物仍处于近战威胁距离")
            self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        _, clear = self.event_rows("relog_mob_clear")
        self.assertEqual((clear["reason"], clear["threat"]), ("escape_failed", "creeper"))

    def test_spawn_backoff_yields_after_45_seconds_of_return_ban_idle_without_observer(self):
        self.relog_to_spawn_then_enter_mine()
        self.threat(8.9)
        self.world.now = 240.0
        self.loop.observer = None
        self.loop.config.idle_sleep_s = 1.0
        self.loop.config.max_seconds = 90.0
        self.planner.registry["return_to_surface"] = surface_return.ReturnToSurface

        def select(state, _failures):
            if not self.world.mobs:
                return PlanDecision(None, "idle", "", stop_episode=True)
            return self.planner.rules._choose_surface_return(state, "继续已开始的返表任务")

        with patch("time.monotonic", side_effect=lambda: self.world.now), \
                patch.object(self.planner, "select", side_effect=select):
            for _ in range(3):
                ban = brake_ledger.record_failure(self.state, "return_to_surface", "replan", "path_not_found",
                                                  "没有可用的返表路径", None, now=self.world.now)
            self.assertEqual(ban.action, "area_ban")
            result = self.loop.run()

        self.assertEqual(result.stop_reason, "goal_stopped_out")
        self.assertEqual([name for name, _ in self.world.calls].count("disconnect"), 2)
        self.assertEqual(self.world.now, 240.0 + 45.0 + 31.0)

    def test_relog_to_tree_crown_descends_before_resuming_work(self):
        open_ground(self.world)
        x, y, z = map(math.floor, ORIGIN)
        x, y = x + 24, y + 4
        spawn = [x + 0.5, y, z + 0.5]
        landing = [x + 1.5, y - 4, z + 0.5]
        self.world.blocks.update({(x, y - 1, z): "mangrove_roots", (x + 1, y - 5, z): "dirt"})
        memo_for(self.state).set_spawn(spawn)
        self.world.moves_on_ready = spawn
        self.threat()

        def select(state, _failures):
            self.assertEqual(state.pos, landing)
            return PlanDecision(None, "idle", "test done", stop_episode=True)

        with patch.object(self.planner, "select", side_effect=select):
            self.loop.run()

        self.assertTrue(self.event_rows("relog_mob_clear")[0]["teleported_to_spawn"])
        end, = self.event_rows("skill_end")
        self.assertEqual((end["skill"], end["outcome"]), ("descend_canopy", "completed"))

    def test_large_displacement_that_does_not_end_near_spawn_keeps_normal_cooldown(self):
        memo_for(self.state).set_spawn(ORIGIN)
        park_return(self, self.world, self.ex, self.state)
        self.world.moves_on_ready = [ORIGIN[0] + 16, *ORIGIN[1:]]
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.assertFalse(surface_return.return_pending(self.state))
        self.assertFalse(surface_return.is_underground(self.state))
        self.threat()
        self.world.now = 135.0
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def test_unreleased_action_lock_keeps_the_session_connected(self):
        self.threat()
        self.world.stop_released = False
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertNotIn("disconnect", [name for name, _ in self.world.calls])

    def test_disabled_policy_leaves_existing_safety_in_charge(self):
        self.threat()
        self.loop.config.enable_mob_relog = False
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        self.assertFalse(self.world.calls)

    def test_mid_skill_relog_aborts_and_dispatches_escape_on_residual(self):
        # A residual beyond the ordinary 12-block skill start gate still needs the handoff.
        self.world.after_relog = [mob("witch", 2, -13)]
        self.loop.run()
        calls = self.world.calls
        disconnect = calls.index(("disconnect", {}))
        self.assertIn(("posture", {"sneak": False, "shield": None}), calls[:disconnect])
        self.assertEqual([name for name, _ in calls].count("dig"), 2)
        self.assertIn("move_to", [name for name, _ in calls[disconnect + 1:]])
        self.assertEqual(self.event_rows("skill_end")[0]["outcome"], "safety_preempted")
        event, = self.event_rows("relog_mob_clear")
        self.assertEqual(event["chunk"], ["overworld", -1, -1])
        self.assertEqual(event["remaining_hostiles"], 1)
        self.assertEqual(event["chunk_backoff_s"], 180.0)
        self.world.st["pos"] = ORIGIN
        self.threat()
        self.world.now = 310.99  # 131 (ready) + 180 seconds.
        self.assertFalse(self.loop._maybe_relog_clear_hostiles())
        # The backoff applies to this chunk, not all of the dimension.
        self.world.st["pos"] = [ORIGIN[0] + 16, *ORIGIN[1:]]
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        self.world.now = 370.99
        self.world.st["pos"] = ORIGIN
        self.threat()
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())

    def test_residual_in_a_new_chunk_does_not_back_off_origin(self):
        self.threat()
        self.world.after_relog = [mob("zombie", 2, 4)]
        self.world.moves_on_ready = [ORIGIN[0] + 9, *ORIGIN[1:]]
        self.assertTrue(self.loop._maybe_relog_clear_hostiles())
        event, = self.event_rows("relog_mob_clear")
        self.assertEqual(event["remaining_hostiles"], 1)
        self.assertEqual(event["chunk_backoff_s"], 0)
