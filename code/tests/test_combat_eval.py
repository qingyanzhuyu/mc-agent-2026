"""Combat safety for hostiles below a dry, grounded player."""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan, Safety, SafetyMonitor
from mcagent.skills.combat_eval import observe_active_relog_hostiles, should_relog_clear_hostiles
from mcagent.skills.mining import mine_step
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


def hostile(name, dy, *, eid=1, dist=4.6):
    return {"id": eid, "name": name, "type": "hostile", "dist": dist,
            "pos": [0.5 + math.sqrt(dist**2 - dy**2), 69.0 + dy, 0.5]}


class CanopyWorld(GridWorld):
    def __init__(self, *mobs, **status):
        super().__init__(pos=(0.5, 69, 0.5), blocks={(0, 68, 0): "oak_leaves"}, items={"oak_log": 1})
        self.st.update(is_day=False, time_of_day=16000, health=7)
        self.st.update(status)
        self.set_mobs(*mobs)
        self.hurt = []

    def set_mobs(self, *mobs):
        self.mobs = mobs
        nearest = min(mobs, key=lambda mob: mob["dist"])
        # The official /status response omits the entity's position (§3.1).
        self.st["nearest_hostile"] = {key: nearest[key] for key in ("id", "name", "dist")}

    def get_entities(self, radius=32, types=None):
        self.calls.append(("get_entities", {"radius": radius, "types": types}))
        return {"entities": [mob for mob in self.mobs if mob["dist"] <= radius]}

    def events(self, since=0, limit=100):
        return {"events": [ev for ev in self.hurt if ev["seq"] > since],
                "last_seq": max(since, len(self.hurt))}


class CombatVerticalThreatTests(unittest.TestCase):
    def test_lower_melee_neither_preempts_nor_relogs(self):
        for name, dy in (("creeper", -4), ("zombie", -4), ("zombie", -3)):
            with self.subTest(name=name, dy=dy):
                world = CanopyWorld(hostile(name, dy), health=20 if name == "creeper" else 7)
                ex, state = world.session()
                monitor = SafetyMonitor(world, state, ex)
                monitor.tick(force_status=True)
                self.assertNotIn("flee", [h["kind"] for h in Safety().hazards(state)])
                self.assertNotIn("stop", [op for op, _ in world.calls])
                self.assertIsNone(should_relog_clear_hostiles(ex, state, None, escape_failed=True))
                if name == "creeper":
                    escape = EmergencyEscape(intent="flee")
                    self.assertFalse(escape.can_start(state))
                    with self.assertRaisesRegex(Replan, "水平位移不足"):
                        drive(escape, ex, state)
                    self.assertFalse(ex.acts)

    def test_keep_reachable_climbing_and_ranged_or_unverified(self):
        for name, dy, status in (
            ("zombie", 0, {}), ("creeper", -2.9, {}), ("creeper", 3, {}),
            ("spider", -4, {}), ("skeleton", -3, {}),
            ("drowned", -4, {}), ("piglin", -4, {}),
            ("zombie", -4, {"on_ground": False}), ("zombie", -4, {"in_water": True}),
            ("zombie", -4, {"in_lava": True}),
        ):
            with self.subTest(name=name, dy=dy, status=status):
                world = CanopyWorld(hostile(name, dy), **status)
                ex, state = world.session()
                SafetyMonitor(world, state, ex).tick(force_status=True)
                self.assertIn(name, [h.get("hostile") for h in Safety().hazards(state) if h["kind"] == "flee"])
                trigger = should_relog_clear_hostiles(ex, state, None, escape_failed=True)
                self.assertIsNotNone(trigger)
                self.assertEqual(trigger.threat, name)

    def test_lower_nearest_does_not_mask_attackers_or_count_toward_surround(self):
        world = CanopyWorld(hostile("creeper", -4), hostile("zombie", -4, eid=2, dist=4.8),
                            hostile("skeleton", -3, eid=3, dist=5.2))
        ex, state = world.session()
        SafetyMonitor(world, state, ex).tick(force_status=True)
        self.assertEqual([h["hostile"] for h in Safety().hazards(state) if h["kind"] == "flee"], ["skeleton"])
        trigger = should_relog_clear_hostiles(ex, state, None, escape_failed=True)
        self.assertIsNotNone(trigger)
        self.assertEqual(trigger.threat, "skeleton")
        self.assertEqual([mob["id"] for mob in trigger.hostiles], [3])

    def test_only_matching_confirmed_hurt_overrides_height(self):
        zombie = hostile("zombie", -4)
        for source in (None, {"id": 99, "name": "zombie"}, {"id": 1, "name": "zombie"}):
            with self.subTest(source=source):
                world = CanopyWorld(zombie)
                ex, state = world.session()
                state.drain(world)
                world.hurt.append({"seq": 1, "type": "hurt", "damage": 2, "source": "mob_attack",
                                   "source_entity": source, "likely_attacker": zombie})
                SafetyMonitor(world, state, ex).tick(force_status=True)
                trigger = should_relog_clear_hostiles(ex, state, None, escape_failed=True)
                if source and source["id"] == 1:
                    self.assertEqual(trigger.threat, "zombie")
                    flee = next(h for h in Safety().hazards(state) if h["kind"] == "flee")
                    self.assertIn("距离", flee["why"])
                else:
                    self.assertIsNone(trigger)

    def test_missing_position_is_not_evidence_of_safety(self):
        world = CanopyWorld(hostile("creeper", -4))
        world.mobs = ()  # No matching /get_entities row to resolve /status.
        ex, state = world.session()
        SafetyMonitor(world, state, ex).tick(force_status=True)
        self.assertIn("stop", [op for op, _ in world.calls])

    def test_same_mob_becomes_a_threat_again_after_ascending(self):
        world = CanopyWorld(hostile("creeper", -4))
        ex, state = world.session()
        monitor = SafetyMonitor(world, state, ex)
        now = time.monotonic()
        with patch("mcagent.runtime.time.monotonic", return_value=now):
            monitor.tick(force_status=True)
        self.assertNotIn("stop", [op for op, _ in world.calls])
        world.set_mobs(hostile("creeper", 0))  # Same ID and distance, different level.
        with patch("mcagent.runtime.time.monotonic", return_value=now + 1.5):
            monitor.tick(force_status=True)
        self.assertIn("stop", [op for op, _ in world.calls])

    def test_monitor_reuses_stationary_lower_melee_scan_without_triggering_escape(self):
        world = CanopyWorld(hostile("zombie", -4, dist=4), velocity=[0, 0, 0])
        ex, state = world.session()
        monitor = SafetyMonitor(world, state, ex)
        with patch("mcagent.runtime.time.monotonic") as clock:
            for beat in range(10):
                clock.return_value = 100 + beat * 0.25
                monitor.tick(force_status=True)
        self.assertEqual(world.calls, [
            ("get_entities", {"radius": 14, "types": ["hostile"]}),
            ("get_entities", {"radius": 14, "types": ["hostile"]}),
        ])

    def test_monitor_does_not_extend_scan_for_shallower_gap_or_motion(self):
        for dy, moving in ((-3.25, False), (-4, True)):
            with self.subTest(dy=dy, moving=moving):
                world = CanopyWorld(hostile("creeper", dy))
                ex, state = world.session()
                monitor = SafetyMonitor(world, state, ex)
                with patch("mcagent.runtime.time.monotonic") as clock:
                    clock.return_value = 100
                    monitor.tick(force_status=True)
                    self.assertNotIn("stop", [op for op, _ in world.calls])
                    world.set_mobs(hostile("creeper", 0))
                    if moving:
                        world.st.update(velocity=[1, 0, 0])
                    clock.return_value += 0.75
                    monitor.tick(force_status=True)
                self.assertIn("stop", [op for op, _ in world.calls])

    def test_mine_step_uses_fresh_hostile_geometry_at_the_checked_landing(self):
        origin, landing = [0.5, 40, 0.5], [1.5, 39, 0.5]
        for kind in ("below", "grounded", "same_level", "unknown", "ranged"):
            with self.subTest(kind=kind):
                creeper = {"id": 1, "name": "creeper", "type": "hostile", "pos": [3.5, 34, 0.5]}

                def sightings(pos, *mobs):
                    return [{**mob, "dist": math.dist(pos, mob["pos"])} for mob in mobs]

                world = CanopyWorld(*sightings(origin, creeper), health=20, pos=origin)
                world.blocks.update({(0, 39, 0): "stone", (1, 38, 0): "stone"})
                ex, state = world.session()
                monitor = SafetyMonitor(world, state, ex)
                move_to = world.move_to

                def move_over_tread(*args, **kwargs):
                    monitor.tick(force_status=True)  # Previous tread used the scan budget.
                    grounded = kind == "grounded"
                    pos = [1.5, 39 if grounded else 39.9, 0.5]
                    world.st.update(pos=pos, on_ground=grounded, velocity=[0, 0 if grounded else -1.568, 0])
                    mob = {**creeper, "pos": [7.5, 39, 0.5]} if kind == "same_level" else creeper
                    others = ({"id": 2, "name": "skeleton", "type": "hostile", "pos": [8.5, 40, 0.5]},)
                    world.set_mobs(*sightings(pos, mob, *(others if kind == "ranged" else ())))
                    if kind == "unknown":
                        world.mobs = ()
                    hazard = monitor.tick(force_status=True)
                    if kind == "ranged":
                        self.assertEqual(hazard and hazard.get("hostile"), "skeleton")
                    world.st.update(pos=landing, on_ground=True, velocity=[0, 0, 0])
                    return move_to(*args, **kwargs)

                should_stop = kind in ("same_level", "unknown")
                with (patch.object(world, "move_to", side_effect=move_over_tread),
                      patch("mcagent.runtime.time.monotonic", return_value=time.monotonic())):
                    flow = mine_step(ex, state, (1, 39, 0))
                    if should_stop:
                        with self.assertRaisesRegex(Replan, "抢占|interrupt"):
                            drive(flow, ex)
                    else:
                        drive(flow, ex)
                        self.assertEqual(state.pos, landing)
                self.assertEqual(any(op == "stop" for op, _ in world.calls), should_stop)


class RelogRockCoverTests(unittest.TestCase):
    def session(self, *mobs, covered=True):
        world = CanopyWorld(*mobs, pos=[0.5, 61.0, 0.5], health=20)
        if covered:
            world.blocks.update({(x, 60, 0): "stone" for x in range(6)})
        ex, state = world.session()
        return world, ex, state

    def test_witch_under_mine_floor_does_not_trigger_alone_or_complete_a_pack(self):
        witch = {**hostile("witch", -13, dist=13.9), "pos": [5.42, 48, 0.5]}
        for others in ((), (
            {**hostile("zombie", 0, eid=2, dist=11), "pos": [-10.5, 61, 0.5]},
            {**hostile("skeleton", 0, eid=3, dist=11), "pos": [11.5, 61, 0.5]},
        )):
            with self.subTest(other_hostiles=len(others)):
                _, ex, state = self.session(witch, *others)
                self.assertIsNone(should_relog_clear_hostiles(ex, state, None))

    def test_cave_spiders_below_deepslate_do_not_complete_a_pack(self):
        player_pos = [-5.5, 1.0, -25588.6]
        positions = ([-6.3, -0.5, -25581], [-16, -5, -25593.8], [-16.5, -5, -25592.8])
        mobs = [
            {"id": eid, "name": "cave_spider", "type": "hostile", "pos": pos,
             "dist": math.dist(player_pos, pos)}
            for eid, pos in enumerate(positions, 1)
        ]
        world = CanopyWorld(*mobs, pos=player_pos, health=19.26)
        world.blocks.update({
            (x, 0, z): "deepslate" for x in range(-17, -3) for z in range(-25595, -25579)
        })
        # A wall also blocks the near-level spider, which must still be counted.
        world.blocks.update({(-6, y, -25586): "deepslate" for y in (1, 2)})
        ex, state = world.session()
        self.assertEqual([mob["id"] for mob in observe_active_relog_hostiles(ex, state)], [1])
        self.assertIsNone(should_relog_clear_hostiles(ex, state, None))

    def test_non_phasing_hostiles_four_blocks_below_or_above_are_filtered(self):
        for name, y, rock_y in (("skeleton", 57, 60), ("zombie", 65, 63)):
            with self.subTest(name=name):
                mob = {**hostile(name, 0, dist=4.5), "pos": [2.5, y, 0.5]}
                world, ex, state = self.session(mob, covered=False)
                world.blocks.update({(x, rock_y, 0): "deepslate" for x in range(3)})
                self.assertIsNone(should_relog_clear_hostiles(ex, state, None, escape_failed=True))

    def test_cave_spider_with_a_clear_sightline_still_triggers(self):
        for y, cover_y in ((61, None), (56, 59), (56, 61)):
            with self.subTest(y=y, cover_y=cover_y):
                mob = {**hostile("cave_spider", 0, dist=math.hypot(5, y - 61)), "pos": [5.5, y, 0.5]}
                world, ex, state = self.session(mob, covered=False)
                if cover_y is not None:
                    # The block covers only the lower ray at Y=59 or only the upper at Y=61.
                    world.blocks[(2, cover_y, 0)] = "deepslate"
                trigger = should_relog_clear_hostiles(ex, state, None, escape_failed=True)
                self.assertEqual((trigger.reason, trigger.threat), ("escape_failed", "cave_spider"))

    def test_confirmed_cave_spider_attacker_is_not_filtered_by_rock(self):
        mob = {**hostile("cave_spider", 0, dist=5.4), "pos": [2.5, 56, 0.5]}
        world, ex, state = self.session(mob)
        self.assertIsNone(should_relog_clear_hostiles(ex, state, None, escape_failed=True))
        state.drain(world)
        world.hurt.append({"seq": 1, "type": "hurt", "damage": 2, "source": "mob_attack",
                           "source_entity": {"id": mob["id"], "name": mob["name"]}})
        state.drain(world)
        trigger = should_relog_clear_hostiles(ex, state, None, escape_failed=True)
        self.assertEqual((trigger.reason, trigger.threat), ("escape_failed", "cave_spider"))

    def test_clear_shot_still_triggers_at_same_level_or_across_open_gap(self):
        for pos in ([3.5, 61, 0.5], [2.5, 56, 0.5]):
            with self.subTest(pos=pos):
                witch = {**hostile("witch", 0), "pos": pos}
                _, ex, state = self.session(witch, covered=False)
                trigger = should_relog_clear_hostiles(ex, state, None)
                self.assertEqual((trigger.reason, trigger.threat), ("unwinnable_hostile", "witch"))

    def test_only_confirmed_attacker_overrides_rock_cover(self):
        witch = {**hostile("witch", 0, dist=5.4), "pos": [2.5, 56, 0.5]}
        for source in (None, {"id": 2, "name": "witch"}, {"id": 1, "name": "witch"}):
            with self.subTest(source=source):
                world, ex, state = self.session(witch)
                state.drain(world)
                world.hurt.append({"seq": 1, "type": "hurt", "damage": 2, "source": "magic",
                                   "source_entity": source, "likely_attacker": witch})
                state.drain(world)
                trigger = should_relog_clear_hostiles(ex, state, None, escape_failed=True)
                if source is not None and source["id"] == witch["id"]:
                    self.assertEqual((trigger.reason, trigger.threat), ("escape_failed", "witch"))
                else:
                    self.assertIsNone(trigger)

    def test_close_creeper_above_and_wall_phasing_vex_are_not_filtered(self):
        for name in ("creeper", "vex"):
            with self.subTest(name=name):
                mob = {**hostile(name, 0, dist=4.2), "pos": [1.5, 65, 0.5]}
                world, ex, state = self.session(mob)
                world.blocks.update({(0, 64, 0): "stone", (1, 64, 0): "stone"})
                trigger = should_relog_clear_hostiles(ex, state, None)
                self.assertEqual((trigger.reason, trigger.threat), ("unwinnable_hostile", name))


class RelogIdleScanTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("mcagent.runtime.time.monotonic", return_value=100.0))

    def session(self, lower_mob):
        world = CanopyWorld(lower_mob)
        ex, state = world.session()
        loop = MainLoop(world, state, ex, CampaignPlanner(), clock=self.clock,
                        config=LoopConfig(enable_monitor=False), log=lambda *_: None)
        return world, state, loop

    def test_ten_idle_beats_only_scan_twice(self):
        world, _, loop = self.session(hostile("zombie", -4, dist=4))
        for beat in range(10):
            self.clock.return_value = 100 + beat * 0.25
            self.assertFalse(loop._maybe_relog_clear_hostiles())
        self.assertEqual(world.calls, [
            ("get_entities", {"radius": 14, "types": ["hostile"]}),
            ("get_entities", {"radius": 14, "types": ["hostile"]}),
        ])

    def test_new_nearest_approach_and_crossing_melee_range_scan_immediately(self):
        for old, new in (
            (hostile("creeper", -4), hostile("creeper", 0, eid=2, dist=4.6)),
            (hostile("creeper", -4), hostile("creeper", 0, dist=3.6)),
            (hostile("creeper", -3, dist=3.04), hostile("creeper", 0, dist=2.99)),
        ):
            with self.subTest(old=old, new=new):
                self.clock.return_value = 100
                world, state, loop = self.session(old)
                self.assertFalse(loop._maybe_relog_clear_hostiles())
                self.clock.return_value += 0.25
                world.set_mobs(new)
                state.set_status(world.status())
                with patch.object(loop, "_relog_clear_hostiles"):
                    self.assertTrue(loop._maybe_relog_clear_hostiles())
                self.assertEqual([op for op, _ in world.calls], ["get_entities", "get_entities", "stop"])

    def test_hurt_event_and_failed_escape_bypass_idle_scan_backoff(self):
        for hurt in (True, False):
            with self.subTest(hurt=hurt):
                self.clock.return_value = 100
                lower_mob = hostile("creeper", -4)
                world, state, loop = self.session(lower_mob)
                state.drain(world)
                self.assertFalse(loop._maybe_relog_clear_hostiles())
                self.clock.return_value += 0.25
                if hurt:
                    world.hurt.append({"seq": 1, "type": "hurt", "source": "explosion",
                                       "source_entity": lower_mob, "damage": 2})
                    state.drain(world)
                else:
                    world.set_mobs(hostile("creeper", 0))
                    state.set_status(world.status())
                    loop._mark_relog_escape_failure()
                with patch.object(loop, "_relog_clear_hostiles"):
                    self.assertTrue(loop._maybe_relog_clear_hostiles())
                self.assertEqual([op for op, _ in world.calls], ["get_entities", "get_entities", "stop"])
