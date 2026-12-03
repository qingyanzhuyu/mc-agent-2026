"""Combat safety for hostiles below a dry, grounded player."""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

from mcagent.runtime import Safety, SafetyMonitor
from mcagent.skills.combat_eval import should_relog_clear_hostiles
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


def hostile(name, dy, *, eid=1, dist=4.6):
    return {"id": eid, "name": name, "type": "hostile", "dist": dist,
            "pos": [0.5 + math.sqrt(dist**2 - dy**2), 69.0 + dy, 0.5]}


class CanopyWorld(GridWorld):
    def __init__(self, *mobs, **status):
        super().__init__(pos=(0.5, 69, 0.5), blocks={(0, 68, 0): "oak_leaves"}, items={"oak_log": 1})
        self.mobs = mobs
        nearest = min(mobs, key=lambda mob: mob["dist"])
        # The official /status response omits the entity's position (§3.1).
        self.st.update(is_day=False, time_of_day=16000, health=7)
        self.st.update(status)
        self.st["nearest_hostile"] = {key: nearest[key] for key in ("id", "name", "dist")}
        self.hurt = []

    def get_entities(self, radius=32, types=None):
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
        world.mobs = (hostile("creeper", 0),)  # Same ID and distance, different level.
        with patch("mcagent.runtime.time.monotonic", return_value=now + 1):
            monitor.tick(force_status=True)
        self.assertIn("stop", [op for op, _ in world.calls])
