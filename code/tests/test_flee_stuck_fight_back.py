"""Offline dispatch, knockback and cover regressions for close flee stalls."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.flee_retry import (
    flee_oscillation_active, flee_retry_scope, flee_stall_active, flee_threat_candidate, record_flee_result,
    stalled_counter_target, stalled_flee_ready, take_flee_fallback_reason,
)
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan, SafetyMonitor
from mcagent.skills.base import Param, Skill, _COOLDOWN, rec
from mcagent.skills.combat_eval import HostileRelog
from mcagent.skills.night_shelter import NightShelter, should_open_shelter
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


STALLED = "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"


class CloseThreatWorld(GridWorld):
    def __init__(self, mob="zombie", *, items=None, health=6):
        super().__init__(blocks={(x, 63, z): "stone" for x in range(-8, 4) for z in range(-2, 3)}, items=items)
        self.st.update(health=health, is_day=False)
        self.mob = {"id": 7, "type": "hostile", "name": mob, "pos": [2.5, 64.0, 0.5]}
        self.hit_receipts = None
        self.reapproach_after_scans = 0

    def get_entities(self, radius=10, **_):
        if self.mob is None or math.dist(self.st["pos"], self.mob["pos"]) > radius:
            return {"entities": []}
        if self.reapproach_after_scans:
            self.reapproach_after_scans -= 1
            if not self.reapproach_after_scans:
                self.mob["pos"][0] = self.st["pos"][0] + 2.6
        return {"entities": [self.mob]}

    def status(self, **kw):
        st = super().status(**kw)
        if self.mob:
            st["nearest_hostile"] = {**self.mob, "dist": math.dist(st["pos"], self.mob["pos"])}
        return st

    def wait_ready(self, timeout=120):
        return self.status()

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.st["held"] = {"name": item}
        return result

    def attack(self, entity_id, timeout_ms, **kw):
        self.calls.append(("attack", {"entity_id": entity_id, **kw}))
        if self.hit_receipts is not None:
            return next(self.hit_receipts)(self)
        self.mob = None
        return {"hits": 1, "killed": True}

    def place(self, item, pos=None, *, stop_on=None):
        if self.st.get("jumping"):
            self.st["pos"][1] = pos[1] + 1.0
        return super().place(item, pos, stop_on=stop_on)


class ScoutFallback(Skill):
    name = "scout_island"
    verified = "live"
    params = {"radius": Param(int, "半径", default=24)}

    def run(self, ex, state):
        yield rec("move_to", ex.move_to(pos=[1.5, 64.0, 1.5], rng=0))


class FleeStuckFightBackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def setup_session(self, **kwargs):
        world = CloseThreatWorld(**kwargs)
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="emergency_escape", focus_args={"intent": "flee"},
                                  registry={"emergency_escape": EmergencyEscape, "scout_island": ScoutFallback})
        return world, ex, state, planner

    @staticmethod
    def record_retreat(world, state, moved):
        start = tuple(state.pos)
        world.st["pos"][0] -= moved
        state.set_status(world.status())
        record_flee_result(state, flee_retry_scope(state), start, "动作受击中断", hurt_interrupted=True)

    def loop(self, world, ex, state, planner, *, max_steps, relog=False, clock=lambda: 0.0,
             cooldown_cap=0.0, log=lambda *_: None):
        return MainLoop(world, state, ex, planner, log=log, clock=clock,
                        config=LoopConfig(enable_monitor=False, enable_mob_relog=relog, enable_roadside_scan=False,
                                          max_steps=max_steps, idle_sleep_s=0.0, failure_cooldown_cap_s=cooldown_cap))

    def test_first_verified_retreat_stall_equips_and_strikes_in_the_same_dispatch(self):
        world, ex, state, _ = self.setup_session(health=8, items={"wooden_sword": 1, "iron_sword": 1})

        def stuck(ex, state, intent):
            pos = list(state.pos)
            pos[0] -= 0.1
            yield rec("move_to", ex.move_to(pos=pos, rng=0))
            state.refresh_status(ex.client, max_age_s=0)
            return False

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=stuck):
            drive(EmergencyEscape(intent="flee"), ex, state)
        self.assertEqual(ex.acts, ["move_to", "equip", "attack", "move_to"])
        self.assertIn(("equip", {"item": "iron_sword", "slot": "hand"}), world.calls)
        hit, = [args for action, args in world.calls if action == "attack"]
        self.assertEqual((hit["entity_id"], hit["max_hits"], hit["chase"]), (7, 1, False))
        self.assertAlmostEqual(state.pos[0], -0.1)

    def test_retreat_stall_at_rounded_strike_range_uses_fresh_entity_distance(self):
        for offset, in_reach in ((0.3, True), (0.7, False)):
            with self.subTest(in_reach=in_reach):
                world, ex, state, _ = self.setup_session(health=8, items={"stone_sword": 1})
                x, y, z = state.pos
                world.mob["pos"] = [x - offset, y + 1, z - 3]  # Both distances round to 3.2.
                status = world.status

                def rounded_status(**kw):
                    st = status(**kw)
                    if world.mob:
                        st["nearest_hostile"]["dist"] = round(st["nearest_hostile"]["dist"], 1)
                    return st

                with patch.object(world, "status", side_effect=rounded_status), \
                        patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                              return_value=self.stationary_retreat):
                    state.set_status(world.status())
                    if in_reach:
                        drive(EmergencyEscape(intent="flee"), ex, state)
                        hit, = [args for action, args in world.calls if action == "attack"]
                        self.assertEqual((hit["entity_id"], hit["chase"]), (7, False))
                        self.assertIsNone(world.mob)
                    else:
                        with self.assertRaisesRegex(Replan, "水平位移不足"):
                            drive(EmergencyEscape(intent="flee"), ex, state)
                        self.assertNotIn("attack", ex.acts)

    def test_fast_replans_at_3_3m_do_not_spin_when_scout_is_unavailable(self):
        world, ex, state, planner = self.setup_session()
        planner.registry.pop("scout_island")
        world.mob["pos"][0] = state.pos[0] + 3.3
        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                   return_value=self.stationary_retreat):
            result = self.loop(world, ex, state, planner, max_steps=8).run()
        self.assertEqual(result.skills_replan, 3)
        self.assertEqual(ex.acts, ["move_to"] * 3)
        self.assertTrue(result.stop_reason.startswith("idle:"))

    def test_stalled_melee_without_scout_waits_but_reopens_when_evidence_changes(self):
        for change in ("expiry", "approach", "hurt", "new_mob"):
            for distance in (3.25, 3.3):
                with self.subTest(change=change, distance=distance):
                    world, _, state, planner = self.setup_session()
                    planner.registry.pop("scout_island")
                    world.mob["pos"][0] = state.pos[0] + distance
                    state.set_status(world.status())
                    start = tuple(state.pos)
                    with patch("mcagent.loop.flee_retry.time") as clock:
                        for now in (0.0, 0.5, 1.0):
                            clock.monotonic.return_value = now
                            self.assertIsInstance(planner.select(state, []).skill, EmergencyEscape)
                            record_flee_result(state, flee_retry_scope(state), start, STALLED, fast=True)
                        clock.monotonic.return_value = 1.5
                        waiting = planner.select(state, [])
                        self.assertIsNone(waiting.skill)
                        self.assertTrue(waiting.safety_escape)
                        if change == "expiry":
                            clock.monotonic.return_value = 6.0
                        elif change == "approach":
                            world.mob["pos"][0] = start[0] + 3.1
                        elif change == "hurt":
                            world.st["health"] -= 1
                        else:
                            world.mob["id"] += 1
                        state.set_status(world.status())
                        retry = planner.select(state, [])
                        self.assertIsInstance(retry.skill, EmergencyEscape)
                        self.assertEqual(retry.skill.args["intent"], "flee")

    @staticmethod
    def stationary_retreat(ex, state, intent):
        yield rec("move_to", ex.move_to(pos=list(state.pos), rng=0))
        state.refresh_status(ex.client, max_age_s=0)
        return False

    def test_first_stall_without_a_weapon_can_pillar_in_the_same_dispatch(self):
        world, ex, state, _ = self.setup_session(items={"cobblestone": 1})
        skill = EmergencyEscape(intent="flee")
        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=self.stationary_retreat):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["move_to", "place"])
        self.assertEqual((state.pos[1], world.blocks[0, 64, 0]), (65.0, "cobblestone"))
        self.assertEqual(skill.verify_done(state), "")

    def test_flee_stall_does_not_trigger_defense_on_a_player_creeper_or_physical_hazard(self):
        for kind in ("player", "creeper", "fire"):
            with self.subTest(kind=kind):
                world, ex, state, _ = self.setup_session(
                    mob="creeper" if kind == "creeper" else "zombie",
                    items={"iron_sword": 1, "cobblestone": 1},
                )
                if kind == "player":
                    world.mob["type"] = "player"

                def retreat(ex, state, intent):
                    yield from self.stationary_retreat(ex, state, intent)
                    if kind == "fire":
                        world.st["on_fire"] = True
                        state.refresh_status(ex.client, max_age_s=0)
                    return False

                state.set_status(world.status())
                with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                           return_value=retreat):
                    with self.assertRaisesRegex(Replan, "水平位移不足"):
                        drive(EmergencyEscape(intent="flee"), ex, state)
                self.assertEqual(ex.acts, ["move_to"])

    def test_actual_path_failure_allows_defense_but_preemption_does_not(self):
        for preempted in (False, True):
            with self.subTest(preempted=preempted):
                _, ex, state, _ = self.setup_session(health=8, items={"iron_sword": 1})

                def no_path(ex, state, intent):
                    yield from self.stationary_retreat(ex, state, intent)
                    cause = ApiError("path_not_found", "无路")
                    if preempted:
                        raise Replan("动作被安全层抢占") from cause
                    raise cause

                with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=no_path):
                    if preempted:
                        with self.assertRaisesRegex(Replan, "抢占"):
                            drive(EmergencyEscape(intent="flee"), ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                    else:
                        drive(EmergencyEscape(intent="flee"), ex, state)
                        self.assertEqual(ex.acts, ["move_to", "equip", "attack", "move_to"])

    def test_third_matching_failure_switches_to_scout_even_when_retreats_are_slow(self):
        world, ex, state, planner = self.setup_session()
        world.mob["pos"][0] = state.pos[0] + 3.3  # Outside the immediate stall-defense range.
        now = 0.0
        logs = []

        def stalled(ex, state, intent):
            nonlocal now
            yield from self.stationary_retreat(ex, state, intent)
            now += 2.0
            return False

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=stalled), \
                patch("mcagent.loop.flee_retry.time") as retry_clock, \
                patch("mcagent.loop.flee_retry.card_hit") as hits:
            retry_clock.monotonic.side_effect = lambda: now
            result = self.loop(world, ex, state, planner, max_steps=4, clock=lambda: now,
                               cooldown_cap=1.0, log=logs.append).run()
        self.assertEqual(result.skills_replan, 3)
        self.assertEqual(ex.acts, ["move_to"] * 4)
        self.assertEqual(state.pos, [1.5, 64.0, 1.5])  # Fourth dispatch is ScoutFallback, not a retreat.
        retry_hit, = [hit for hit in hits.call_args_list if hit.args[0] == "C-1230"]
        self.assertIn(STALLED, retry_hit.args[1])
        self.assertTrue(any("scout_island" in line and "贴身撤退 10 秒内连败三次" in line
                            and STALLED in line for line in logs))

    def test_three_stalled_retreats_then_locked_counterattack_and_resume_work(self):
        for items, weapon in (({}, "hand"), ({"iron_pickaxe": 1}, "iron_pickaxe"),
                              ({"iron_pickaxe": 1, "stone_axe": 1}, "stone_axe")):
            with self.subTest(weapon=weapon):
                world, ex, state, _ = self.setup_session(health=9, items=items)
                world.mob["pos"][0] = state.pos[0] + 3.0
                planner = CampaignPlanner(mode="focus", focus_skill=ScoutFallback.name,
                                          registry={"emergency_escape": EmergencyEscape,
                                                    ScoutFallback.name: ScoutFallback})

                def knockback(world):
                    world.mob["pos"][0] += 1.0
                    world.reapproach_after_scans = 2
                    return {"hits": 1, "interval_ms": 900}

                def killed(world):
                    world.mob = None
                    return {"hits": 1, "killed": weapon != "hand"}  # Final death can arrive after the swing reply.

                world.hit_receipts = iter((knockback, killed))
                world.advancements = lambda **_: {
                    "advancements": [] if world.mob else [{"id": "minecraft:adventure/kill_a_mob"}],
                }
                with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                           return_value=self.stationary_retreat), \
                        patch("mcagent.skills.stalled_defense.wait_attack_cooldown") as cooldown:
                    result = self.loop(world, ex, state, planner, max_steps=6).run()
                self.assertEqual(result.skills_replan, 3)
                self.assertEqual(ex.acts, ["move_to"] * 3 + ["attack"] * 2 + ["move_to"])
                hits = [args for action, args in world.calls if action == "attack"]
                self.assertEqual([(h["entity_id"], h["weapon"], h["max_hits"], h["chase"]) for h in hits],
                                 [(7, weapon, 1, False)] * 2)
                interval = 1.25 if weapon == "stone_axe" else 0.9
                self.assertEqual(cooldown.call_args.args[1], interval)
                self.assertIn("minecraft:adventure/kill_a_mob", state.completed_advancements)
                self.assertEqual(state.pos, [1.5, 64.0, 1.5])

    def test_fast_stalls_lock_zombie_at_3_6m_without_chasing(self):
        world, ex, state, planner = self.setup_session(health=9, items={"iron_sword": 1})
        world.mob["pos"][0] = state.pos[0] - 3.6
        state.set_status(world.status())
        with patch("mcagent.loop.flee_retry.time") as clock:
            for now in (0.1, 0.2, 0.3):
                clock.monotonic.return_value = now
                self.assertIsNone(stalled_counter_target(state, world))
                record_flee_result(state, flee_retry_scope(state), tuple(state.pos), STALLED,
                                   fast=True, client=world)
            self.assertEqual(stalled_counter_target(state, world), ("zombie", 7))
            skill = planner.select(state, []).skill
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["attack"])
        hit, = [args for action, args in world.calls if action == "attack"]
        self.assertEqual((hit["entity_id"], hit["chase"]), (7, False))

    @staticmethod
    def completed_retreat(world, state, *, distance, hurt=False, source=None):
        start = tuple(state.pos)
        candidate = flee_threat_candidate(state, world)
        epoch = state.damage_epoch
        world.st["pos"][0] -= 0.5
        if world.mob is not None:
            world.mob["pos"][0] = world.st["pos"][0] + distance
        if hurt:
            world.st["health"] -= 1
        state.set_status(world.status())
        if source is not None:
            seq = state.last_seq + 1
            event = {"type": "hurt", "seq": seq, "damage": 1, "source": "mob_attack", "source_entity": source}
            with patch.object(world, "events", return_value={"events": [event], "last_seq": seq}):
                state.drain(world)
            state.clear_recent_hurt()  # The loop acknowledges the safety intent before recording completion.
        return record_flee_result(state, flee_retry_scope(state), start, "", counter_candidate=candidate,
                                  damage_epoch=epoch, client=world)

    def test_three_completed_retreats_against_same_zombie_dispatch_counter(self):
        world, ex, state, planner = self.setup_session(health=14, items={"iron_sword": 1})
        with patch("mcagent.loop.flee_retry.time") as clock:
            for now in (2, 4, 6):
                clock.monotonic.return_value = now
                self.assertEqual(self.completed_retreat(world, state, distance=4.0, hurt=True), now == 6)
                self.assertEqual(stalled_counter_target(state, world), ("zombie", 7) if now == 6 else None)
            skill = planner.select(state, []).skill
            # The locked counter reobserves the target when it closes into strike range.
            world.mob["pos"][0] = state.pos[0] + 2.6
            state.set_status(world.status())
            drive(skill, ex, state)
            self.assertEqual(ex.acts, ["attack"])
            hit, = [args for action, args in world.calls if action == "attack"]
            self.assertEqual((hit["entity_id"], hit["chase"]), (7, False))

    def test_completed_retreat_clearance_discards_even_an_armed_chase(self):
        for clearance in (15.0, None):
            with self.subTest(clearance=clearance):
                world, _, state, _ = self.setup_session(health=14, items={"iron_sword": 1})
                with patch("mcagent.loop.flee_retry.time") as clock:
                    for now in (2, 4, 6):
                        clock.monotonic.return_value = now
                        self.completed_retreat(world, state, distance=4.0)
                    self.assertEqual(stalled_counter_target(state, world), ("zombie", 7))
                    clock.monotonic.return_value = 8
                    mob = world.mob
                    if clearance is None:
                        world.mob = None
                    self.assertFalse(self.completed_retreat(world, state, distance=clearance))
                    world.mob = mob
                    mob["pos"][0] = state.pos[0] + 4.0
                    state.set_status(world.status())
                    self.assertIsNone(stalled_counter_target(state, world))
                    for now in (10, 12, 14):
                        clock.monotonic.return_value = now
                        self.assertEqual(self.completed_retreat(world, state, distance=4.0), now == 14)

    def test_completed_chase_requires_three_observations_in_25_seconds_for_one_entity(self):
        world, _, state, _ = self.setup_session(health=14)
        with patch("mcagent.loop.flee_retry.time") as clock:
            for now, mob_id in ((2, 7), (4, 7), (6, 8), (8, 7), (30, 7), (33, 7), (35, 7)):
                clock.monotonic.return_value = now
                world.mob["id"] = mob_id
                state.set_status(world.status())
                self.assertEqual(self.completed_retreat(world, state, distance=4.0), now == 35)
                self.assertEqual(stalled_counter_target(state, world), ("zombie", 7) if now == 35 else None)

    def test_only_fresh_contact_by_same_attacker_extends_completed_counter_range(self):
        for attacker in (("zombie", 7), ("spider", 8)):
            with self.subTest(attacker=attacker), patch("mcagent.loop.flee_retry.time") as clock, \
                    patch("mcagent.runtime.time", clock):
                clock.time.return_value = 1000.0
                clock.monotonic.return_value = 1.0
                world, _, state, _ = self.setup_session(health=14)
                state.drain(world)
                for now, distance in ((2, 6.0), (4, 6.0), (6, 5.0)):
                    clock.monotonic.return_value = now
                    source = {"name": attacker[0], "id": attacker[1]} if now == 6 else None
                    self.assertEqual(
                        self.completed_retreat(world, state, distance=distance, hurt=True, source=source),
                        now == 6 and attacker == ("zombie", 7),
                    )
                self.assertEqual(stalled_counter_target(state, world), attacker if attacker[0] == "zombie" else None)
                clock.monotonic.return_value = 11
                self.assertIsNone(stalled_counter_target(state, world))
                world.mob["pos"][0] = state.pos[0] + 4.0
                state.set_status(world.status())
                self.assertEqual(stalled_counter_target(state, world), ("zombie", 7))

    def test_completed_chase_uses_cover_for_critical_health_or_creeper(self):
        for mob, hp, distance in (("zombie", 3, 2.5), ("creeper", 14, 4.0)):
            with self.subTest(mob=mob):
                world, ex, state, planner = self.setup_session(
                    mob=mob, health=hp, items={"cobblestone": 4},
                )
                with patch("mcagent.loop.flee_retry.time") as clock:
                    for now in (2, 4, 6):
                        clock.monotonic.return_value = now
                        self.assertEqual(self.completed_retreat(world, state, distance=distance), now == 6)
                    self.assertIsNone(stalled_counter_target(state, world))
                    self.assertTrue(stalled_flee_ready(state, world))
                    drive(planner.select(state, []).skill, ex, state)
                self.assertEqual(ex.acts, ["place", "place"])
                self.assertEqual(state.pos[1], 66.0)

    def test_completed_chase_dispatches_cover_instead_of_counter_when_outnumbered(self):
        world, ex, state, planner = self.setup_session(health=14, items={"cobblestone": 4})
        primary = world.get_entities

        def hostiles(radius=10, **kwargs):
            rows = primary(radius=radius, **kwargs)["entities"]
            x, _, z = world.st["pos"]
            if radius >= 4.0:
                rows.extend({"id": entity, "type": "hostile", "name": "zombie", "pos": [x, 64.0, z + offset]}
                            for entity, offset in ((8, -4.0), (9, 4.0)))
            return {"entities": rows}

        with patch.object(world, "get_entities", side_effect=hostiles), patch("mcagent.loop.flee_retry.time") as clock:
            for now in (2, 4, 6):
                clock.monotonic.return_value = now
                self.assertEqual(self.completed_retreat(world, state, distance=2.5), now == 6)
            self.assertIsNone(stalled_counter_target(state, world))
            drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts, ["place", "place"])

    def test_locked_zombie_waits_for_reach_or_seals_when_wait_expires(self):
        for closes_gap in (True, False):
            with self.subTest(closes_gap=closes_gap):
                world, ex, state, planner = self.setup_session(health=9, items={"dirt": 10})
                start = tuple(state.pos)
                world.mob["pos"][0] = start[0] - 4.4
                state.set_status(world.status())
                for _ in range(3):
                    record_flee_result(state, flee_retry_scope(state), start, STALLED, fast=True, client=world)
                skill = planner.select(state, []).skill
                now = 100.0

                def sleep(seconds):
                    nonlocal now
                    now += seconds
                    self.assertEqual(ex.acts, [])
                    if closes_gap and now >= 101.5:
                        world.mob["pos"][0] = start[0] - 3.6

                with patch("mcagent.skills.stalled_defense.time") as clock:
                    clock.monotonic.side_effect = lambda: now
                    clock.sleep.side_effect = sleep
                    drive(skill, ex, state)
                self.assertEqual(tuple(state.pos), start)
                if closes_gap:
                    self.assertEqual(ex.acts, ["attack"])
                else:
                    self.assertAlmostEqual(now, 102.0)
                    self.assertEqual(ex.acts, ["place"] * 10)
                    self.assertTrue(state.is_in_sealed_shelter())

    def test_fast_stalls_against_unfightable_threats_arm_both_backoffs(self):
        for name in ("enderman", "zombie"):
            with self.subTest(name=name):
                world, _, state, _ = self.setup_session(mob=name, health=9)
                start = tuple(state.pos)
                world.mob["pos"][0] = start[0] - 3.8
                state.set_status(world.status())
                rows = [world.mob]
                if name == "zombie":
                    rows += [
                        {**world.mob, "id": 8, "pos": [start[0] - 4, start[1], start[2] + 1]},
                        {**world.mob, "id": 9, "pos": [start[0] - 4, start[1], start[2] - 1]},
                    ]
                with patch.object(world, "get_entities", return_value={"entities": rows}), \
                        patch("mcagent.loop.flee_retry.time") as clock:
                    for now, reason in ((0.1, "path_not_found"),
                                        (0.2, "脱离未完成：未找到可确认的安全退路"), (0.3, STALLED)):
                        clock.monotonic.return_value = now
                        record_flee_result(state, flee_retry_scope(state), start, reason, fast=True, client=world)
                        self.assertEqual(flee_stall_active(state), now >= 0.2)
                        self.assertEqual(flee_oscillation_active(state), now == 0.3)
                    self.assertIsNone(stalled_counter_target(state, world))
                    clock.monotonic.return_value = 15.29
                    self.assertTrue(flee_oscillation_active(state))
                    clock.monotonic.return_value = 15.3
                    self.assertFalse(flee_stall_active(state))

    def test_fast_cell_backoff_reopens_immediately_after_damage(self):
        world, _, state, _ = self.setup_session(mob="skeleton", health=9)
        world.mob["pos"][0] = state.pos[0] - 4.0
        state.set_status(world.status())
        for _ in range(2):
            record_flee_result(state, flee_retry_scope(state), tuple(state.pos), STALLED,
                               fast=True, client=world)
        self.assertTrue(flee_stall_active(state))
        world.st["health"] = 8
        state.set_status(world.status())
        self.assertFalse(flee_stall_active(state))

    def test_status_only_rounded_distance_still_dispatches_counterattack(self):
        world, ex, state, planner = self.setup_session(health=11, items={"iron_pickaxe": 1})
        x, y, z = state.pos
        world.mob["pos"] = [x + 3, y + 1, z - 0.3]  # ep-000672: actual 3.176 m, status 3.2.
        full_status = world.status

        def coarse_status(**kw):
            st = full_status(**kw)
            if world.mob is not None:
                st["nearest_hostile"] = {"id": 7, "name": "zombie", "dist": 3.2}
            return st

        with patch.object(world, "status", side_effect=coarse_status), \
                patch("mcagent.skills.safety_escape._resolve_escape_hazard_step",
                      return_value=self.stationary_retreat):
            result = self.loop(world, ex, state, planner, max_steps=5).run()
        self.assertEqual(result.skills_replan, 3)
        self.assertEqual(ex.acts, ["move_to"] * 3 + ["attack"])
        self.assertIsNone(world.mob)

    def test_same_entity_counts_across_cells_and_other_threat_but_expires(self):
        world, _, state, planner = self.setup_session(health=9)
        with patch("mcagent.loop.flee_retry.time") as clock:
            for now, target_id, x in ((0.0, 7, 0.5), (20.0, 8, 1.5),
                                      (30.0, 7, 2.5), (55.0, 7, 3.5)):
                clock.monotonic.return_value = now
                world.st["pos"][0] = x
                world.mob.update(id=target_id, pos=[x + 3.0, 64, 0.5])
                state.set_status(world.status())
                self.assertFalse(planner.select(state, []).skill.defending_against_hostile)
                record_flee_result(state, flee_retry_scope(state), tuple(state.pos), STALLED, fast=True)
            self.assertTrue(planner.select(state, []).skill.defending_against_hostile)
            clock.monotonic.return_value = 61.0
            self.assertFalse(planner.select(state, []).skill.defending_against_hostile)

    def test_monitor_defers_heal_to_locked_defense_but_stops_for_lava(self):
        for lava in (False, True):
            with self.subTest(lava=lava):
                world, ex, state, planner = self.setup_session(health=8)
                for _ in range(3):
                    record_flee_result(state, flee_retry_scope(state), tuple(state.pos), STALLED, fast=True)
                stops = []
                monitor_ex = SimpleNamespace(active_action="attack", emergency=lambda reason, _: stops.append(reason))
                monitor = SafetyMonitor(world, state, monitor_ex)

                def during_swing(world):
                    world.st["in_lava"] = lava
                    state.set_status(world.status())
                    monitor._dispatch()
                    world.st["in_lava"] = False
                    world.mob = None
                    return {"hits": 1, "killed": True}

                world.hit_receipts = iter((during_swing,))
                drive(planner.select(state, []).skill, ex, state)
                self.assertEqual(ex.acts, ["attack"])
                if lava:
                    reason, = stops
                    self.assertIn("escape_lava", reason)
                else:
                    self.assertEqual(stops, [])

    def test_falling_to_six_hp_seals_walls_and_roof_before_the_next_hit(self):
        world, ex, state, planner = self.setup_session(health=9, items={"dirt": 10})
        world.mob["pos"][0] = state.pos[0] + 3.0
        state.set_status(world.status())
        for _ in range(3):
            record_flee_result(state, flee_retry_scope(state), tuple(state.pos), STALLED, fast=True)

        def knocked_to_six(world):
            world.st["health"] = 6
            return {"hits": 1, "killed": False}

        world.hit_receipts = iter((knocked_to_six,))
        drive(planner.select(state, []).skill, ex, state)
        planner.registry[NightShelter.name] = NightShelter
        world.st.update(is_day=True, time_of_day=1000, food=20)
        state.set_status(world.status())
        self.assertEqual(ex.acts, ["attack"] + ["place"] * 10)
        self.assertEqual(state.pos, [0.5, 64.0, 0.5])
        self.assertEqual(world.blocks[(0, 66, 0)], "dirt")
        self.assertTrue(all(world.blocks[(x, y, z)] == "dirt"
                            for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)) for y in (64, 65)))
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertFalse(should_open_shelter(state, state.st))
        recovery = planner.rules.choose_urgent_survival_or_safe_mode(state).skill
        self.assertIsInstance(recovery, NightShelter)
        recovery.step(ex, state)
        recovery.abort()
        self.assertEqual(ex.acts, ["attack"] + ["place"] * 10)
        world.mob = None
        world.st["health"] = 10
        state.set_status(world.status())
        self.assertTrue(should_open_shelter(state, state.st))
        self.assertNotIn("minecraft:adventure/kill_a_mob", state.completed_advancements)

    def test_streak_requires_three_consecutive_failures_in_a_rolling_window(self):
        _, _, state, _ = self.setup_session()
        scope, start = flee_retry_scope(state), tuple(state.pos)
        with patch("mcagent.loop.flee_retry.time") as clock:
            for now, reason in ((0, STALLED), (1, STALLED), (2, "path_not_found"),
                                (3, STALLED), (12, STALLED), (13, STALLED), (14, STALLED)):
                with self.subTest(now=now):
                    clock.monotonic.return_value = now
                    record_flee_result(state, scope, start, reason, fast=True)
                    self.assertEqual(bool(take_flee_fallback_reason(state)), now in (2, 14))
            self.assertFalse(take_flee_fallback_reason(state))

    def test_ready_counterattack_runs_before_relog(self):
        world, ex, state, planner = self.setup_session(health=8, items={"iron_sword": 1})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        with patch("mcagent.loop.engine.should_relog_clear_hostiles",
                   return_value=HostileRelog("escape_failed", [world.mob])):
            result = self.loop(world, ex, state, planner, max_steps=4, relog=True).run()
        self.assertEqual(ex.acts, ["equip", "attack", "move_to"])
        self.assertEqual(result.skills_completed, 1)

    def run_stall_then_defense(self, world, ex, state, planner, *, max_steps):
        retreats = 0

        def flee(ex, state, intent):
            nonlocal retreats
            retreats += 1
            x = state.pos[0] - 0.1 if retreats == 1 else -7.5
            yield rec("move_to", ex.move_to(pos=[x, 64, 0.5], rng=0))
            state.refresh_status(world, max_age_s=0)
            return retreats > 1

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=flee), \
                patch("mcagent.skills.stalled_defense.wait_attack_cooldown"):
            return self.loop(world, ex, state, planner, max_steps=max_steps).run()

    def test_knockback_keeps_defending_without_dispatching_scout(self):
        world, ex, state, planner = self.setup_session(health=8, mob="spider", items={"stone_sword": 1})
        world.blocks[-1, 64, 0] = "grass_block"

        def knockback(world):
            world.mob["pos"][0] = world.st["pos"][0] + 3.25
            world.reapproach_after_scans = 2
            return {"hits": 1, "killed": False}

        def landed(_):
            return {"hits": 1, "killed": False}

        world.hit_receipts = iter((knockback, landed, landed, landed))
        result = self.run_stall_then_defense(world, ex, state, planner, max_steps=7)
        self.assertEqual(ex.acts, ["move_to", "equip", *["attack"] * 4, "move_to"])
        self.assertEqual(result.skills_completed, 1)
        self.assertEqual(result.skills_replan, 0)
        self.assertEqual(state.pos, [-7.5, 64.0, 0.5])

    def test_interruption_after_a_landed_hit_does_not_trigger_fast_failure_scout(self):
        world, ex, state, planner = self.setup_session(health=8, items={"iron_sword": 1})
        world.hit_receipts = iter((lambda _: {"hits": 1, "killed": False, "interrupted_by": "stop"},))

        result = self.run_stall_then_defense(world, ex, state, planner, max_steps=4)

        self.assertEqual(result.skills_replan, 1)  # Only the real interruption replans.
        self.assertEqual(ex.acts, ["move_to", "equip", "attack", "move_to"])
        self.assertEqual(state.pos, [-7.5, 64.0, 0.5])  # Ordinary retreat, not the scout fallback.

    def test_knockback_with_headroom_and_blocks_prefers_cover_to_waiting(self):
        world, ex, state, planner = self.setup_session(
            health=8, mob="spider", items={"stone_sword": 1, "cobblestone": 1},
        )
        world.blocks[-1, 64, 0] = "grass_block"
        for _ in range(2):
            self.record_retreat(world, state, 0.1)

        def knockback(world):
            world.mob["pos"][0] = world.st["pos"][0] + 3.15
            return {"hits": 1, "killed": False}

        world.hit_receipts = iter((knockback,))
        skill = planner.select(state, []).skill
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts, ["equip", "attack", "place"])
        self.assertEqual(state.pos[1], 65.0)

    def test_two_short_retreats_prioritize_two_block_cover_at_six_hp(self):
        world, ex, state, planner = self.setup_session(
            mob="spider", health=6, items={"stone_sword": 1, "cobblestone": 4},
        )
        world.mob["pos"][0] = 2.9  # 2.6 m after two 0.1 m retreats.
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        start_x, _, start_z = state.pos
        skill = planner.select(state, []).skill
        drive(skill, ex, state)

        self.assertEqual(ex.acts, ["place", "place"])
        self.assertEqual(state.pos, [start_x, 66.0, start_z])
        self.assertEqual([world.blocks[math.floor(start_x), y, math.floor(start_z)] for y in (64, 65)],
                         ["cobblestone", "cobblestone"])
        self.assertEqual(skill.verify_done(state), "")
        self.assertFalse(world.st["jumping"])

    def test_pillar_defense_strikes_from_the_top_without_chasing(self):
        world, ex, state, planner = self.setup_session(
            mob="spider", items={"stone_sword": 1, "cobblestone": 4},
        )
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        place = world.place

        def approach_pillar(item, pos=None, **kw):
            result = place(item, pos, **kw)
            if world.st["pos"][1] == 66:
                world.mob["pos"][0] = world.st["pos"][0] + 1.6
            return result

        start_x, _, start_z = state.pos
        skill = planner.select(state, []).skill
        with patch.object(world, "place", side_effect=approach_pillar):
            drive(skill, ex, state)

        self.assertEqual(ex.acts, ["place", "place", "attack"])
        hit, = [args for action, args in world.calls if action == "attack"]
        self.assertEqual((hit["entity_id"], hit["max_hits"], hit["chase"], hit["weapon"]),
                         (7, 1, False, "stone_sword"))
        self.assertIsNone(world.mob)
        self.assertEqual(state.pos, [start_x, 66.0, start_z])
        self.assertEqual(skill.verify_done(state), "")

    def test_outer_ranged_threat_vetoes_exposed_pillar(self):
        world, ex, state, planner = self.setup_session(
            health=8, mob="spider", items={"stone_sword": 1, "cobblestone": 4},
        )
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        scan = world.get_entities
        skeleton = {"id": 8, "type": "hostile", "name": "skeleton", "pos": [11.5, 64.0, 0.5]}

        def mixed_hostiles(radius=10, **kw):
            result = scan(radius=radius, **kw)
            if math.dist(world.st["pos"], skeleton["pos"]) <= radius:
                result["entities"].append(skeleton)
            return result

        with patch.object(world, "get_entities", side_effect=mixed_hostiles):
            drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(world.items["cobblestone"], 4)
        self.assertEqual(state.pos[1], 64.0)

    def test_only_one_clear_overhead_cell_keeps_the_ground_defense(self):
        world, ex, state, planner = self.setup_session(health=8, items={"stone_sword": 1, "cobblestone": 4})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        x, _, z = state.pos
        world.blocks[math.floor(x), 67, math.floor(z)] = "stone"

        drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts[:2], ["equip", "attack"])
        self.assertEqual(world.items["cobblestone"], 4)
        self.assertEqual(state.pos[1], 64.0)

    def test_partial_pillar_does_not_waive_retreat_verification(self):
        world, ex, state, planner = self.setup_session(items={"stone_sword": 1, "cobblestone": 4})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        place = world.place

        def fail_second_block(item, pos=None, **kw):
            if pos[1] == 65:
                raise ApiError("place_failed", "second block not placed")
            return place(item, pos, **kw)

        def stuck_again(ex, state, intent):
            yield rec("escape_noop", {})
            return False

        skill = planner.select(state, []).skill
        with patch.object(world, "place", side_effect=fail_second_block), \
                patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=stuck_again):
            with self.assertRaisesRegex(Replan, "水平位移不足"):
                drive(skill, ex, state)
        self.assertEqual(state.pos[1], 65.0)
        self.assertFalse(world.st["jumping"])
        self.assertNotIn("attack", ex.acts)

    def test_creeper_builds_a_pillar_and_completes_without_attacking(self):
        world, ex, state, planner = self.setup_session(mob="creeper", items={"iron_sword": 1, "cobblestone": 4})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        skill = planner.select(state, []).skill
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts, ["place", "place"])
        self.assertEqual(state.pos[1], 66.0)
        self.assertFalse(world.st["jumping"])

    def test_fast_creeper_stalls_at_four_blocks_dispatch_cover(self):
        world, ex, state, planner = self.setup_session(mob="creeper", items={"cobblestone": 4})
        world.mob["pos"][0] = state.pos[0] + 4.0
        state.set_status(world.status())
        with patch("mcagent.loop.flee_retry.time") as clock:
            for now in (0.1, 0.2):
                clock.monotonic.return_value = now
                record_flee_result(state, flee_retry_scope(state), tuple(state.pos), STALLED,
                                   fast=True, client=world)
            skill = planner.select(state, []).skill
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts, ["place", "place"])
        self.assertEqual(state.pos[1], 66.0)

    def test_moving_retreat_resets_consecutive_short_failures(self):
        world, ex, state, planner = self.setup_session(items={"iron_sword": 1})
        world.mob["pos"][0] = 1.5
        for moved in (0.1, 1.1, 0.1):
            self.record_retreat(world, state, moved)

        def retreat(ex, state, intent):
            yield rec("move_to", ex.move_to(pos=[-7.5, 64.0, 0.5], rng=0))
            state.refresh_status(world, max_age_s=0)
            return True

        with patch("mcagent.skills.safety_escape._resolve_escape_hazard_step", return_value=retreat):
            drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(state.pos, [-7.5, 64.0, 0.5])

    def test_becoming_critical_while_equipping_prefers_cover(self):
        world, ex, state, planner = self.setup_session(health=8, items={"iron_sword": 1, "cobblestone": 1})
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        equip = world.equip

        def injured(*args, **kwargs):
            result = equip(*args, **kwargs)
            world.st["health"] = 3
            return result

        skill = planner.select(state, []).skill
        with patch.object(world, "equip", side_effect=injured):
            drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts, ["equip", "place"])
        self.assertEqual(state.pos[1], 65.0)

    def test_critical_hp_under_a_roof_cuts_and_seals_a_wall_pocket(self):
        world, ex, state, planner = self.setup_session(
            health=3, items={"iron_sword": 1, "stone_pickaxe": 1, "cobblestone": 2},
        )
        for x in (-1, 0):
            world.blocks[x, 66, 0] = "stone"
            for y in (64, 65):
                for z in (-1, 1):
                    world.blocks[x, y, z] = "stone"
        for y in (64, 65):
            world.blocks[-1, y, 0] = world.blocks[-2, y, 0] = "stone"
        for _ in range(2):
            self.record_retreat(world, state, 0.1)
        drive(planner.select(state, []).skill, ex, state)
        self.assertEqual(ex.acts, ["equip", "dig", "dig", "move_to", "place", "place"])
        self.assertEqual(state.pos, [-0.5, 64.0, 0.5])
        self.assertEqual([world.blocks[0, y, 0] for y in (64, 65)], ["cobblestone", "cobblestone"])
